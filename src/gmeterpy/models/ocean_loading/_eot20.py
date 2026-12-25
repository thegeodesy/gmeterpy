"""Read the EOT20 v1.0.0 ocean heights and integrate one grid at a time."""

import struct
import zlib
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryFile
from zipfile import BadZipFile, ZipFile
from zipfile import Path as ZipPath

import numpy as np

from ._harmonics import MAJOR, OceanLoadingHarmonics, _check_geometry

WAVES = (*MAJOR, "MM", "MF")
_LAT = np.linspace(-90, 90, 1441)
_LON = np.linspace(0, 360, 2881)

# Reserve 80 km for unresolved local attraction, plus half the diagonal
# of a 1/8° cell at the equator (less than 10 km).
_EXCLUSION_M = 90_000


def _folder(archive):
    """Select only the ocean height members of the provider archive."""
    counts = Counter(archive.namelist())
    for wave in WAVES:
        name = f"ocean_tides/{wave}_ocean_eot20.nc"
        if counts[name] != 1:
            raise ValueError(f"Expected exactly one {name} in the EOT20 archive")
    return ZipPath(archive, at="ocean_tides/")


@contextmanager
def _grids(source):
    """Accept extracted files, the ocean ZIP or the complete distribution."""
    path = Path(source)
    if path.is_dir():
        yield path
        return

    try:
        with ZipFile(path) as outer:
            if "ocean_tides.zip" not in outer.namelist():
                yield _folder(outer)
                return

            # Random access to a compressed nested archive would inflate it
            # repeatedly. Stage only the ocean archive, never the load tides.
            if outer.namelist().count("ocean_tides.zip") != 1:
                raise ValueError("Duplicate ocean_tides.zip in EOT20 archive")
            if outer.getinfo("ocean_tides.zip").file_size > 1_500_000_000:
                raise ValueError("Unexpected size of EOT20 ocean_tides.zip")
            with TemporaryFile() as staged:
                with outer.open("ocean_tides.zip") as member:
                    copyfileobj(member, staged, length=1024 * 1024)
                with ZipFile(staged) as archive:
                    yield _folder(archive)
    except (BadZipFile, zlib.error, RuntimeError) as exc:
        raise ValueError(f"Invalid EOT20 archive: {exc}") from exc


def _attribute(obj, name):
    value = obj.attrs.get(name, "")
    if isinstance(value, bytes):
        value = value.decode()
    return value.strip() if isinstance(value, str) else ""


def _fields(grid, wave):
    """Reject load tides, swapped constituents, packed data and shifted axes."""
    if (
        _attribute(grid, "project") != "EOT20"
        or _attribute(grid, "product_version") != "1.0.0"
        or not _attribute(grid, "title").endswith(", ocean tide component")
    ):
        raise ValueError("Expected EOT20 v1.0.0 ocean tide heights")

    for name, unit, axis in (
        ("lat", "degrees_north", _LAT),
        ("lon", "degrees_east", _LON),
    ):
        field = grid[name]
        if (
            field.shape != axis.shape
            or _attribute(field, "units") != unit
            or "scale_factor" in field.attrs
            or "add_offset" in field.attrs
            or not np.allclose(field[:], axis, atol=1e-7, rtol=0)
        ):
            raise ValueError(f"Unexpected EOT20 {name} grid")

    fields = []
    for name in ("real", "imag", "amplitude", "phase"):
        field = grid[name]
        component = "imaginary" if name == "imag" else name
        label = f"Ocean tide {component} component at {wave} frequency"
        unit = "degrees" if name == "phase" else "cm"
        if (
            field.shape != (_LAT.size, _LON.size)
            or field.dtype.kind != "f"
            or _attribute(field, "long_name") != label
            or _attribute(field, "units") != unit
            or "scale_factor" in field.attrs
            or "add_offset" in field.attrs
            or not np.all(field.attrs.get("_FillValue", 0) == 0)
        ):
            raise ValueError(f"Unexpected EOT20 {wave} {name} field")
        fields.append(field)
    return fields


def _integrate(grid, wave, weights, excluded, regional=None):
    """Accumulate the complex response in latitude strips to bound memory."""
    real, imag, amplitude, phase = _fields(grid, wave)
    total = 0j
    has_water = False
    for start in range(0, _LAT.size, 96):
        rows = slice(start, start + 96)
        height = real[rows, :] - 1j * imag[rows, :]
        a = amplitude[rows, :]
        lag = phase[rows, :]
        if (
            not np.isfinite(height).all()
            or not np.isfinite(a).all()
            or not np.isfinite(lag).all()
        ):
            raise ValueError(f"Non-finite EOT20 {wave} heights or phases")
        if np.any(a < 0) or not np.allclose(
            height, a * np.exp(-1j * np.deg2rad(lag)), rtol=0, atol=1e-9
        ):
            raise ValueError(f"Inconsistent EOT20 {wave} amplitude or Greenwich lag")

        # A zero quadrature or a zero phase can occur in a valid wet cell.
        # Each constituent has its own support. Check every wave.
        if excluded is not None and np.any(height[excluded[rows]]):
            raise ValueError(
                f"EOT20 {wave} water within 90 km requires coastal refinement"
            )
        has_water |= np.any(height)
        total += np.einsum("ij,ij->", weights[rows], height)

    if not has_water:
        raise ValueError(f"Empty EOT20 {wave} ocean grid")
    if regional is None:
        return complex(total), None

    rows = regional.rows
    heights = real[rows, :] - 1j * imag[rows, :]
    local, distance = regional.integrate(heights, wave)
    return complex(total + local), distance


def _read_wave(path, wave, weights, excluded, regional):
    """Hash exactly the NetCDF bytes used to compute this constituent."""
    import pyfive

    with path.open("rb") as stream:
        raw = stream.read(150_000_001)
    if len(raw) > 150_000_000 or not raw.startswith(b"\x89HDF\r\n\x1a\n"):
        raise ValueError(f"Expected the EOT20 NetCDF-4 grid {path.name}")

    try:
        with BytesIO(raw) as buffer, pyfive.File(buffer) as grid:
            value, distance = _integrate(grid, wave, weights, excluded, regional)
    except KeyError as exc:
        raise ValueError(f"Missing EOT20 field in {path.name}: {exc}") from exc
    # The HDF5 decoder also uses assertions for unsupported record headers.
    except (
        AssertionError,
        struct.error,
        IndexError,
        RuntimeError,
        TypeError,
        zlib.error,
    ) as exc:
        raise ValueError(f"Cannot decode EOT20 grid {path.name}: {exc}") from exc

    return value, distance, (path.name, sha256(raw).hexdigest())


def _station_coefficients(
    source, latitude_deg, longitude_deg, height_m, coastline, local
):
    """Prepare the ten native gravity waves with their grid and response hashes."""
    from ._convolution import station_weights

    method = "Spherical convolution with Wang PREM and finite-height attraction"
    regional = None
    shoreline = None
    if coastline is not None:
        from ._coastline import regional_land
        from ._regional import regional_water

        is_land, shoreline = regional_land(coastline, latitude_deg, longitude_deg)
        regional = regional_water(
            is_land, _LAT, _LON, latitude_deg, longitude_deg, height_m, local
        )
        method += f", {shoreline.description} (40-80 km taper)"
        if abs(latitude_deg) > 66:
            method += ". EOT20 uses FES2014 poleward of 66 degrees"

    with _grids(source) as folder:
        paths = {wave: folder / f"{wave}_ocean_eot20.nc" for wave in WAVES}
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f"Missing EOT20 ocean tide grid: {path}")

        weights, excluded, sources = station_weights(
            _LAT,
            _LON,
            latitude_deg,
            longitude_deg,
            height_m,
            _EXCLUSION_M,
            regional=regional is not None,
        )
        if shoreline is not None:
            sources += shoreline.sources

        values = []
        distances = []
        for wave, path in paths.items():
            value, distance, digest = _read_wave(
                path, wave, weights, excluded, regional
            )
            values.append(value)
            if distance is not None:
                distances.append(distance)
            sources += (digest,)

    return tuple(values), sources, max(distances, default=None), method


def eot20_harmonics(
    source,
    *,
    point,
    latitude_deg,
    longitude_deg,
    height_above_sea_m,
    recorded_elevation_m=None,
    coastline=None,
    local_shoreline=None,
    tide_gauge=None,
    local_radius_m=None,
):
    """Calculate ten ocean loading gravity harmonics from EOT20 ocean heights.

    Supply the EOT20 ocean height grids once per sensor location. The
    resulting station can be reused at different epochs with `ocean_loading`
    or exported as gravity BLQ with `gmeterpy.io.BLQTable.from_gravity`.

    Parameters
    ----------
    source : str or path-like
        Local EOT20 v1.0.0 distribution [1]_. Pass the complete EOT20.zip,
        its ocean_tides.zip member or the extracted directory containing
        the individual NetCDF-4 ocean tide files. Reading the complete
        archive uses about 1.2 GB of temporary disk space.
    point : str
        Single-line station identifier for the result and BLQ record.
        Omit commas, the BLQ position marker ``lon/lat`` and the comment
        prefix ``$$``.
    latitude_deg, longitude_deg : float
        WGS84 latitude in degrees north (±66 for inland calculations,
        ±85 with `coastline`) and longitude in degrees east (±180).
        The geodetic angles locate the station on the sphere.
    height_above_sea_m : float
        Nonnegative sensor height in metres above the water surface used
        for direct attraction. This can differ from ellipsoidal height.
    recorded_elevation_m : float, optional
        Elevation in the instrument record, in metres. By default the
        GABL provider expects the sensor height. This check is independent
        of the attraction calculation and is not stored in BLQ.
    coastline : str or path-like, optional
        Enable regional integration with a local provider ZIP or its
        extracted shapefile. From 60° S through 85° N use GSHHG 2.3.7
        full-resolution level 1 [3]_ (``GSHHS_f_L1.shp``). South of
        60° S use the high-resolution SCAR Antarctic Digital Database
        (ADD) coastline polygons v7.12 [7]_ or v7.13 [8]_. If extracted,
        keep the matching ``.dbf`` surface table beside the ``.shp`` file.
        All required files are checked by SHA-256. The station must lie
        strictly inside land. The default (None) keeps the inland calculation
        and its 90 km exclusion.
    local_shoreline : str or path-like, optional
        GeoJSON land polygons [4]_ in WGS84 longitude, latitude order
        (degrees). Supply a 2D Polygon, MultiPolygon, Feature or
        FeatureCollection without a CRS override. The station must lie
        strictly inside land in both maps. Include all land within the
        local disk. Unmapped areas and holes are treated as tidal water.
        Fill lakes and any basins isolated from the sea before use.
    tide_gauge : str or path-like, optional
        UTF-8 CSV for one representative gauge. The header selects the
        input type. Use ``time_utc,water_level_m`` for quality-controlled
        observations such as ``2020-03-13T00:00:00Z,4.73``. Supply finite
        levels relative to a single datum, in strictly increasing UTC
        order, spanning at least 365 days. Omit gaps. Hourly sampling
        is suitable. The fit requires final IERS B coverage.

        Alternatively, use ``constituent,amplitude_m,greenwich_lag_deg``
        for harmonic constants such as ``M2,1.1,310.1``. Supply one row
        per selected Q1, O1, P1, K1, N2, M2, S2 or K2 wave. Amplitudes
        are nonnegative metres. Lags are degrees from 0 through 360,
        positive for delayed high water relative to Greenwich. Remove
        nodal modulation before supplying these constants.
    local_radius_m : float, optional
        Radius of the station-centred disk in metres, greater than zero
        and at most 40,000. Choose it within the area covered by the map
        and represented by the gauge. Supply all three local arguments
        together with `coastline`. By default there is no local replacement.

    Returns
    -------
    OceanLoadingHarmonics
        Downward gravity effects in µGal for Q1, O1, P1, K1, N2, M2, S2,
        K2, Mm and Mf. Each coefficient is A exp(−i g) for amplitude A
        and Greenwich lag g. The result includes SHA-256 digests of the
        ten grids and the two load Love number tables. Regional results
        also include the shoreline file digests and ``max_extrapolation_km``,
        the greatest sample-to-atlas distance across the ten waves.
        A local solution records the disk radius, replaced waves, gauge
        method, planar response in µGal/m and digests of the local inputs.

    Raises
    ------
    ValueError
        If the station, grids or shoreline are invalid, the site is outside
        the supported area, regional water lacks height data, or a nonzero
        ocean node lies within 90 km and no coastline was supplied.
        Also raised for incomplete local inputs, a dry local disk or
        observations that cannot resolve the fitted constituents.
    OSError
        If inputs cannot be read or temporary storage is unavailable.
    RuntimeError
        If the installed Earth orientation data change during the gauge fit.

    Notes
    -----
    Use the default only at independently known inland sites. The 90 km
    screen reserves 80 km for unresolved local attraction and 10 km for
    the half-diagonal of a grid cell. It tests grid support, not shoreline
    distance. Beyond the ±66° altimetry domain, EOT20 uses FES2014
    heights [2]_. Polar stations require a regional shoreline even when
    the atlas shows no nearby water.

    With a coastline, 641 concentric rings with 720 sectors per ring
    replace the global grid inside 40 km. A cosine taper gives the global
    grid full weight at 80 km. For each constituent, wet sector midpoints
    take the nearest nonzero complex height in a local latitude/longitude
    plane scaled by the cosine of station latitude. The search extends
    2.5° in each scaled direction. Inspect the reported distance, especially
    near islands or narrow channels where the nearest node may lie across
    land. The 85° station limit bounds distortion in this local plane.

    GSHHG level 1 excludes inland water. The Antarctic calculation tests
    sector centres in WGS84 Antarctic Polar Stereographic (EPSG:3031).
    Land, ice shelves, ice tongues and rumples are excluded from the
    regional water load. Only polygons classified as land can host a
    station. This ice-front approximation omits tides beneath floating
    ice. Check the mapped ice front and nearby water against local
    observations and include the ice in any local dry-area polygons.

    Local attraction
    ~~~~~~~~~~~~~~~~
    At a harbour the height of the sensor above nearby water can dominate
    the attraction [5]_. For each supplied principal wave, first subtract
    the attraction at sensor height minus that at sea level in the disk,
    using the original regional cells and fractional boundary ring. Then
    add the attraction of a uniform local tide with the gauge amplitude
    and lag. The surface attraction and elastic loading remain regional.
    Unlisted waves and both long-period terms Mm and Mf are unchanged.

    The local water response is G times density times the solid angle
    subtended by water at the sensor [6]_. The calculation joins projected
    vertices by straight segments in a WGS84 azimuthal equidistant plane.
    It assumes a horizontal surface, a fixed shoreline and a linear
    response about mean sea level. It cannot account for drying flats,
    nonlinear attraction or spatial phase changes across the disk.

    For observations the fit uses equal weights, a constant, a trend
    and 31 harmonics with the same UT1, TT and FES nodal convention as
    `ocean_loading`. The additional lines are Mm, Mf, MSf, Mtm, M1, S1,
    J1, OO1, 2N2, Mu2, Nu2, L2, T2, MN4, M4, MS4, S4, M6, 2MS6, 2SM6,
    M8, Sa and Ssa. They absorb other water-level variations during the
    fit. Only the eight principal waves enter the local gravity term.
    The fit rejects a design condition number of 1,000 or more. Screen
    observations for datum shifts, missing-value codes and outliers
    before use. The first pyTMD import may create its cache directory.

    Earth response
    ~~~~~~~~~~~~~~

    The atlas convolution retains native water heights and their mean. It uses
    spherical cell areas on a 6,371 km sphere with half weights at both
    copies of the Greenwich meridian. Direct attraction uses the sensor
    height. The elastic term uses the surface Wang PREM response from
    `gravity_response` (CE frame, water density 1,027 kg/m³). We sum the
    constant high-degree tail analytically and taper the remaining series
    from degree 8,192 to 16,384. Seasonal Sa and Ssa are omitted. No minor
    constituents are inferred.

    References
    ----------
    .. [1] EOT20 data, https://doi.org/10.17882/79489
    .. [2] Hart-Davis et al. (2021), https://doi.org/10.5194/essd-13-3869-2021
    .. [3] Wessel and Smith, GSHHG, https://www.soest.hawaii.edu/pwessel/gshhg/
    .. [4] GeoJSON, https://www.rfc-editor.org/rfc/rfc7946
    .. [5] Voigt et al. (2023), https://doi.org/10.1093/gji/ggad147
    .. [6] Van Oosterom and Strackee (1983), https://doi.org/10.1109/TBME.1983.325207
    .. [7] Gerrish et al. (2026), SCAR ADD v7.12 high-resolution Antarctic
       coastline polygons, UK Polar Data Centre, CC BY 4.0,
       https://doi.org/10.5285/13c4d2f1-8903-4d7f-8977-592121975554
    .. [8] Gerrish et al. (2026), SCAR ADD v7.13 high-resolution Antarctic
       coastline polygons, UK Polar Data Centre, CC BY 4.0,
       https://doi.org/10.5285/1c81cf24-576f-43df-be72-a5c7dbb51ffb

    Examples
    --------
    With a local copy of the distribution, prepare a station for the GABL
    command's ``--ocean-blq`` option.

    >>> from gmeterpy.models.ocean_loading import eot20_harmonics
    >>> from gmeterpy.io import BLQTable, write_blq
    >>> site = eot20_harmonics(  # doctest: +SKIP
    ...     "EOT20.zip", point="A", latitude_deg=48, longitude_deg=15,
    ...     height_above_sea_m=250,
    ... )
    >>> write_blq("A.blq", BLQTable.from_gravity(site))  # doctest: +SKIP

    Prepare regional harmonics and check how far the atlas was extrapolated.

    >>> coast = eot20_harmonics(  # doctest: +SKIP
    ...     "EOT20.zip", point="ME", latitude_deg=60.2172, longitude_deg=24.3958,
    ...     height_above_sea_m=55.6, coastline="gshhg.zip",
    ... )
    >>> round(coast.max_extrapolation_km, 2)  # doctest: +SKIP
    22.52

    Use the SCAR v7.12 polygon archive for a station near Syowa, Antarctica.

    >>> polar = eot20_harmonics(  # doctest: +SKIP
    ...     "EOT20.zip", point="SYK", latitude_deg=-69.0067347222222,
    ...     longitude_deg=39.5856919444444, height_above_sea_m=21.492,
    ...     coastline="antarctic.zip",
    ... )
    >>> round(polar.max_extrapolation_km, 2)  # doctest: +SKIP
    15.44

    At a harbour, use a detailed land map and nearby gauge within 2,224 m.

    >>> harbour = eot20_harmonics(  # doctest: +SKIP
    ...     "EOT20.zip", point="AWI", latitude_deg=54.17790, longitude_deg=7.89176,
    ...     height_above_sea_m=2.31, coastline="gshhg.zip",
    ...     local_shoreline="land.geojson", tide_gauge="hourly.csv",
    ...     local_radius_m=2224,
    ... )
    """
    if (
        not isinstance(point, str)
        or not point
        or point.strip() != point
        or point.startswith("$$")
        or "," in point
        or "lon/lat" in point.lower()
        or point.splitlines() != [point]
    ):
        raise ValueError("Expected a single-line station name suitable for BLQ")

    _check_geometry(
        latitude_deg, longitude_deg, height_above_sea_m, recorded_elevation_m
    )
    if abs(latitude_deg) > 85:
        raise ValueError("Regional EOT20 integration is limited to ±85° latitude")
    if coastline is None and abs(latitude_deg) > 66:
        raise ValueError("EOT20 stations beyond ±66° require a regional coastline")
    if height_above_sea_m < 0:
        raise ValueError("Expected a nonnegative sensor height above sea level")

    local = None
    inputs = (local_shoreline, tide_gauge, local_radius_m)
    if any(value is not None for value in inputs):
        if coastline is None or any(value is None for value in inputs):
            raise ValueError(
                "Local attraction requires coastline, local_shoreline, tide_gauge and local_radius_m"
            )
        from ._local import local_attraction

        local = local_attraction(
            local_shoreline,
            tide_gauge,
            local_radius_m,
            latitude_deg,
            longitude_deg,
            height_above_sea_m,
        )

    values, sources, distance, method = _station_coefficients(
        source,
        float(latitude_deg),
        float(longitude_deg),
        float(height_above_sea_m),
        coastline,
        local,
    )
    if local is not None:
        method += ". " + local.method
        sources += local.sources

    return OceanLoadingHarmonics(
        point=point,
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
        height_above_sea_m=height_above_sea_m,
        recorded_elevation_m=recorded_elevation_m,
        model="EOT20 v1.0.0",
        method=method,
        mass_policy="native",
        constituents=WAVES,
        coefficients_uGal=values,
        source_sha256=sources,
        max_extrapolation_km=distance,
    )
