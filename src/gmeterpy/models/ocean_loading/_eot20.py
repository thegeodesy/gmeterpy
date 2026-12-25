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

from ._harmonics import OceanLoadingHarmonics, _check_geometry

WAVES = ("Q1", "O1", "P1", "K1", "N2", "M2", "S2", "K2", "MM", "MF")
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


def _integrate(grid, wave, weights, excluded):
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
        if np.any(height[excluded[rows]]):
            raise ValueError(
                f"EOT20 {wave} water within 90 km requires coastal refinement"
            )
        has_water |= np.any(height)
        total += np.einsum("ij,ij->", weights[rows], height)

    if not has_water:
        raise ValueError(f"Empty EOT20 {wave} ocean grid")
    return complex(total)


def _read_wave(path, wave, weights, excluded):
    """Hash exactly the NetCDF bytes used to compute this constituent."""
    import pyfive

    with path.open("rb") as stream:
        raw = stream.read(150_000_001)
    if len(raw) > 150_000_000 or not raw.startswith(b"\x89HDF\r\n\x1a\n"):
        raise ValueError(f"Expected the EOT20 NetCDF-4 grid {path.name}")

    try:
        with BytesIO(raw) as buffer, pyfive.File(buffer) as grid:
            value = _integrate(grid, wave, weights, excluded)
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

    return value, (path.name, sha256(raw).hexdigest())


def _station_coefficients(source, latitude_deg, longitude_deg, height_m):
    """Prepare the ten native gravity waves with their grid and response hashes."""
    from ._convolution import station_weights

    with _grids(source) as folder:
        paths = {wave: folder / f"{wave}_ocean_eot20.nc" for wave in WAVES}
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f"Missing EOT20 ocean tide grid: {path}")

        weights, excluded, sources = station_weights(
            _LAT, _LON, latitude_deg, longitude_deg, height_m, _EXCLUSION_M
        )
        values = []
        for wave, path in paths.items():
            value, digest = _read_wave(path, wave, weights, excluded)
            values.append(value)
            sources += (digest,)

    return tuple(values), sources


def eot20_harmonics(
    source,
    *,
    point,
    latitude_deg,
    longitude_deg,
    height_above_sea_m,
    recorded_elevation_m=None,
):
    """Calculate ten ocean loading gravity harmonics for an inland station.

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
        WGS84 latitude in degrees north (±66) and longitude in degrees
        east (±180). The geodetic angles locate the station on the sphere.
    height_above_sea_m : float
        Nonnegative sensor height in metres above the water surface used
        for direct attraction. This can differ from ellipsoidal height.
    recorded_elevation_m : float, optional
        Elevation in the instrument record, in metres. By default the
        GABL provider expects the sensor height. This check is independent
        of the attraction calculation and is not stored in BLQ.

    Returns
    -------
    OceanLoadingHarmonics
        Downward gravity effects in µGal for Q1, O1, P1, K1, N2, M2, S2,
        K2, Mm and Mf. Each coefficient is A exp(−i g) for amplitude A
        and Greenwich lag g. The result includes SHA-256 digests of the
        ten grids and the two load Love number tables.

    Raises
    ------
    ValueError
        If the station or grids are invalid, the latitude is outside the
        supported range or a nonzero ocean node lies within 90 km.
    OSError
        If the grids or response tables cannot be read or temporary
        storage is unavailable.

    Notes
    -----
    Use only at independently known inland sites. The 90 km screen
    reserves 80 km for unresolved local attraction and 10 km for the
    half-diagonal of a grid cell. It tests grid support, not shoreline
    distance. The latitude limit follows the EOT20 altimetry domain [2]_.

    The convolution retains native water heights and their mean. It uses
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
    if abs(latitude_deg) > 66:
        raise ValueError("EOT20 station latitude must be within ±66°")
    if height_above_sea_m < 0:
        raise ValueError("Expected a nonnegative sensor height above sea level")

    values, sources = _station_coefficients(
        source, float(latitude_deg), float(longitude_deg), float(height_above_sea_m)
    )
    return OceanLoadingHarmonics(
        point=point,
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
        height_above_sea_m=height_above_sea_m,
        recorded_elevation_m=recorded_elevation_m,
        model="EOT20 v1.0.0",
        method="Spherical convolution with Wang PREM and finite-height attraction",
        mass_policy="native",
        constituents=WAVES,
        coefficients_uGal=values,
        source_sha256=sources,
    )
