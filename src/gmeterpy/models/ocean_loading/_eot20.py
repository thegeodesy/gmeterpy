"""Read the EOT20 v1.0.0 ocean heights and integrate one grid at a time."""

import zlib
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryFile
from zipfile import BadZipFile, ZipFile
from zipfile import Path as ZipPath

import numpy as np

from ._atlas import Grid, attribute, integrate_station
from ._harmonics import MAJOR

WAVES = (*MAJOR, "MM", "MF")

_LAT = np.linspace(-90, 90, 1441)
_LON = np.linspace(0, 360, 2881)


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


def _fields(grid, wave):
    """Reject load tides, swapped constituents, packed data and shifted axes."""
    if (
        attribute(grid, "project") != "EOT20"
        or attribute(grid, "product_version") != "1.0.0"
        or not attribute(grid, "title").endswith(", ocean tide component")
    ):
        raise ValueError("Expected EOT20 v1.0.0 ocean tide heights")

    for name, unit, axis in (
        ("lat", "degrees_north", _LAT),
        ("lon", "degrees_east", _LON),
    ):
        field = grid[name]
        if (
            field.shape != axis.shape
            or attribute(field, "units") != unit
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
            or attribute(field, "long_name") != label
            or attribute(field, "units") != unit
            or "scale_factor" in field.attrs
            or "add_offset" in field.attrs
            or not np.all(field.attrs.get("_FillValue", 0) == 0)
        ):
            raise ValueError(f"Unexpected EOT20 {wave} {name} field")
        fields.append(field)
    return fields


def _integrate(grid, wave, integral, excluded, regional=None):
    """Accumulate the complex response in latitude strips to bound memory."""
    real, imag, amplitude, phase = _fields(grid, wave)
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
        integral.add(rows, height)

    if not has_water:
        raise ValueError(f"Empty EOT20 {wave} ocean grid")

    total, mean = integral.result()
    if regional is None:
        return total, None

    rows = regional.rows
    heights = real[rows, :] - 1j * imag[rows, :]
    local, distance = regional.integrate(heights, wave, mean=mean, integral=integral)
    return complex(total + local), distance


def _ocean_files(source):
    """Read only the requested ocean heights, one NetCDF member at a time."""
    with _grids(source) as folder:
        for wave in WAVES:
            path = folder / f"{wave}_ocean_eot20.nc"
            if not path.is_file():
                raise FileNotFoundError(f"Missing EOT20 ocean tide grid: {path}")

            with path.open("rb") as stream:
                raw = stream.read(150_000_001)
            yield wave, path.name, raw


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
    local_integration="height",
    spherical_harmonic_degree=None,
    mass_policy="native",
    diagnostics=False,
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
        observations such as ``2020-03-13T00:00:00Z,4.73``. Omit seconds for
        whole minutes or give up to nine fractional digits for seconds.
        Supply finite levels relative to a single datum in strictly increasing
        UTC order, spanning at least 365 days. Omit gaps. Hourly sampling
        is suitable. The fit requires final IERS B coverage.

        Alternatively, use ``constituent,amplitude_m,greenwich_lag_deg``
        for harmonic constants such as ``M2,1.1,310.1``. Supply one row
        per selected Q1, O1, P1, K1, N2, M2, S2 or K2 wave. Amplitudes
        are nonnegative metres. Lags are degrees from 0 through 360,
        positive for delayed high water relative to Greenwich. Remove
        nodal modulation before supplying these constants.
    local_radius_m : float, optional
        Radius of the station-centred disk in metres, greater than zero
        and at most 40,000. Supply with `coastline` and `local_shoreline`.
        The survey must cover the disk, and any gauge must represent
        water throughout it. Omit the local inputs for a regional or
        inland calculation.
    local_integration : {"height", "full"}, optional
        With local inputs, the default ``"height"`` requires `tide_gauge`
        and replaces only the height increment of the supplied waves.
        Choose ``"full"`` to integrate all three gravity terms in the
        surveyed disk for every wave. This requires the two shorelines
        and the radius. If supplied, the gauge sets a uniform complex
        height for each of its principal waves. Other waves, including
        Mm and Mf, use the nearest supported EOT20 heights.
    spherical_harmonic_degree : int, optional
        Maximum degree and order for a finite spherical harmonic sum,
        0 to 1,439 inclusive.
        By default use spatial convolution. A supplied degree applies
        to the global sea-level response. The height adjustment and
        regional and local terms remain spatial. Check convergence
        across degrees, especially near abrupt changes in ocean height.
    mass_policy : {"native", "wet"}, optional
        Keep the published heights by default. With ``"wet"``, subtract
        each constituent's area-weighted complex mean over the wet nodes
        of its source grid.
        Apply the same offset to regional and local atlas samples.
        Gauge heights are unchanged. See the notes below for the assumptions.
    diagnostics : bool, optional
        Set True to retain one `OceanLoadingDiagnostic` per constituent
        in the result's `diagnostics` tuple. Each record gives the terms
        in µGal, wet area fraction, source water balance in cm and
        sampling distance in km. Full local integration also reports
        the source and contributions of the surveyed disk. Diagnostics
        require extra work and memory. The default is False.

    Returns
    -------
    OceanLoadingHarmonics
        Downward gravity effects in µGal for Q1, O1, P1, K1, N2, M2, S2,
        K2, Mm and Mf. Each coefficient is A exp(−i g) for amplitude A
        and Greenwich lag g. The result includes SHA-256 digests of the
        ten grids and the two load Love number tables. Regional results
        also include the shoreline file digests and ``max_extrapolation_km``,
        the greatest sample-to-atlas distance across the ten waves.
        A local solution records the integration mode, disk radius,
        local input digests and any gauge waves and fit method. Height-only
        solutions also include the planar response in µGal/m.

    Raises
    ------
    TypeError
        For a non-integer spherical harmonic degree or non-boolean
        `diagnostics` option.
    ValueError
        If the mass policy or degree is unsupported. Also raised if
        the station, grids or shoreline are invalid, the site is outside
        the supported area, regional water lacks height data, or a nonzero
        ocean node lies within 90 km and no coastline was supplied.
        Also raised for an unknown local mode, incomplete local inputs,
        a dry or unresolved disk or observations that cannot resolve
        the fitted constituents.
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

    Local shoreline integration
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~
    At a harbour the height of the sensor above nearby water can dominate
    the attraction [5]_. Both modes join the projected vertices by
    straight segments in a WGS84 azimuthal equidistant plane centred at
    the station. They assume a fixed shoreline and linear response about
    mean sea level. Neither resolves intertidal flooding or drying.

    In height mode, subtract the regional height increment inside the
    disk for each supplied principal wave. Add the planar attraction of
    a uniform tide with the gauge amplitude and lag. Surface attraction
    and elastic loading remain regional. Unlisted waves are unchanged.

    In full mode, retain only the regional area outside the disk,
    splitting the boundary ring by spherical area. Integrate sea-level
    attraction, elastic loading and the change in attraction at sensor
    height on the detailed water mask. Sample 480 logarithmically
    spaced rings from the closest water to the disk edge at 1,440
    azimuths. The spherical kernels use the projected radii as arc
    lengths. Each wet midpoint without a gauge height uses the same
    nearest-node search as the regional mesh. Small channels can fall
    between midpoints. Check the mapped water and sampling distances,
    especially near barriers and on coarse long-period grids.

    For a uniform gauge tide the planar response is G times density
    times the solid angle subtended by the water [6]_. In full mode
    its polygon integral replaces the planar part of the midpoint sum,
    retaining the spherical remainder. A single gauge cannot represent
    phase or amplitude gradients across the disk.

    For observations the fit uses equal weights, a constant, a trend
    and 31 harmonics with the same UT1, TT and FES nodal convention as
    `ocean_loading`. The additional lines are Mm, Mf, MSf, Mtm, M1, S1,
    J1, OO1, 2N2, Mu2, Nu2, L2, T2, MN4, M4, MS4, S4, M6, 2MS6, 2SM6,
    M8, Sa and Ssa. They absorb other water-level variations during the
    fit. Only the eight principal waves use the fitted gauge heights.
    The fit rejects a design condition number of 1,000 or more. Screen
    observations for datum shifts, missing-value codes and outliers
    before use. The first pyTMD import may create its cache directory.

    Earth response
    ~~~~~~~~~~~~~~

    Both methods use the original EOT20 mask for each constituent. With
    ``mass_policy="wet"``, the area-weighted sum of complex water heights
    vanishes on that mask before regional refinement. This assumes a
    closed ocean and constant water density. The mean also shifts the
    sampled regional and local atlas heights, even at a wet zero. A
    refined coastline or a gauge can change the final mass integral.

    Cell areas use a 6,371 km sphere with half weights at both
    copies of the Greenwich meridian. Direct attraction uses the sensor
    height. The elastic term uses the surface Wang PREM response from
    `gravity_response` (CE frame, water density 1,027 kg/m³). Seasonal Sa
    and Ssa are omitted. No minor constituents are inferred.

    The default spatial convolution sums the constant high-degree tail
    analytically and tapers the residual from degree 8,192 to 16,384.
    With `spherical_harmonic_degree`, sum every degree and order from
    zero to the chosen limit without a spectral taper or tail. The
    addition theorem [9]_ gives the contribution of each cell to the
    ocean height harmonic at the station. Apply the sea-level response
    [10]_ to these contributions. Add the difference in direct attraction
    between sensor height and sea level in physical space. With a
    coastline the global field has the same 40–80 km transition as the
    default method. The regional mesh still uses spatial convolution.
    A sharp cutoff can cause ringing near land and sea boundaries.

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
    .. [9] NIST Digital Library of Mathematical Functions, Eq. 14.30.9.
       https://dlmf.nist.gov/14.30.E9
    .. [10] Sulzbach et al. (2022), Eq. 8.
       https://doi.org/10.1007/s00190-022-01609-w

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

    Conserve mass on the ocean grid and integrate the adjusted heights
    with a finite spherical harmonic sum.

    >>> site = eot20_harmonics(  # doctest: +SKIP
    ...     "EOT20.zip", point="110A", latitude_deg=55.855,
    ...     longitude_deg=37.516, height_above_sea_m=153,
    ...     spherical_harmonic_degree=1120, mass_policy="wet", diagnostics=True,
    ... )
    >>> site.mass_policy, len(site.constituents)  # doctest: +SKIP
    ('wet', 10)
    >>> m2 = next(r for r in site.diagnostics if r.constituent == "M2")  # doctest: +SKIP
    >>> abs(m2.mass_residual_cm) < 1e-12  # doctest: +SKIP
    True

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

    Use the same map with atlas heights alone. Inspect the source of
    the M2 tide before exporting the harmonics for GABL.

    >>> island = eot20_harmonics(  # doctest: +SKIP
    ...     "EOT20.zip", point="AWI", latitude_deg=54.17790, longitude_deg=7.89176,
    ...     height_above_sea_m=2.31, coastline="gshhg.zip",
    ...     local_shoreline="land.geojson", local_radius_m=2224,
    ...     local_integration="full", diagnostics=True,
    ... )
    >>> island.diagnostics[island.constituents.index("M2")].local_source  # doctest: +SKIP
    'atlas'
    """
    grid = Grid(
        latitude=_LAT,
        longitude=_LON,
        exclusion_m=90_000,
        waves=WAVES,
        files=_ocean_files(source),
        integrate=_integrate,
    )
    return integrate_station(
        [grid],
        model="EOT20 v1.0.0",
        polar_note="EOT20 uses FES2014 poleward of 66 degrees",
        point=point,
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
        height_above_sea_m=height_above_sea_m,
        recorded_elevation_m=recorded_elevation_m,
        coastline=coastline,
        local_shoreline=local_shoreline,
        tide_gauge=tide_gauge,
        local_radius_m=local_radius_m,
        local_integration=local_integration,
        spherical_harmonic_degree=spherical_harmonic_degree,
        mass_policy=mass_policy,
        diagnostics=diagnostics,
    )
