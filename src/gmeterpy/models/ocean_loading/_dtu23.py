"""Read the DTU23 ocean tide grids in the original compressed ASCII format."""

from gzip import GzipFile
from io import BytesIO
from zipfile import ZipFile

import numpy as np

from ._atlas import Grid, integrate_heights, integrate_station
from ._got55 import re14_grid
from ._harmonics import MAJOR

_LAT = np.linspace(-90, 90, 2881)
_LON = np.linspace(0, 360, 5761)


def _ocean_files(source):
    """Select only the eight BLQ waves from the verified provider ZIP."""
    with ZipFile(source) as archive:
        for wave in MAJOR:
            name = f"{wave}_DTU23.d.gz"
            yield wave, name, archive.read(f"DTU23/{name}")


def _open_ascii(raw, name):
    return GzipFile(filename=name, fileobj=BytesIO(raw), mode="rb")


def _field(stream, wave, quantity, unit):
    """Read a DTU23 amplitude or lag field in south-to-north row order."""
    title = stream.readline().split()
    label = stream.readline().split()
    shape = tuple(map(int, stream.readline().split()))
    latitude = tuple(map(float, stream.readline().split()))
    longitude = tuple(map(float, stream.readline().split()))
    fills = tuple(map(float, stream.readline().split()))
    layout = stream.readline().strip()

    if (
        title != f"{wave} DTU23 ocean tide constituent".encode().split()
        or label != [quantity, unit]
        or shape != (_LAT.size, _LON.size)
        or latitude != (-90, 90)
        or longitude != (0, 360)
        or fills != (999, 999)
        or layout != b"(11f7.2)"
    ):
        raise ValueError(f"Unexpected DTU23 {wave} {quantity.decode()} header")

    # Eleven seven-character numbers per line, followed by a newline.
    # The final short line ends each latitude row. Read whole rows in
    # blocks so the two ASCII fields need no temporary uncompressed file.
    nlat, nlon = shape
    row_bytes = 7 * nlon + (nlon + 10) // 11
    result = np.empty(shape)
    for start in range(0, nlat, 96):
        rows = min(96, nlat - start)
        block = stream.read(rows * row_bytes)
        values = np.fromstring(block, sep=" ")
        if values.size != rows * nlon:
            raise ValueError(f"Incomplete DTU23 {wave} {quantity.decode()} field")
        result[start : start + rows] = values.reshape(rows, nlon)

    return result


def _integrate(stream, wave, integral, excluded, regional):
    amplitude = _field(stream, wave, b"Amplitude", b"(cm)")
    phase = _field(stream, wave, b"Phase", b"(degrees)")
    if stream.read(1):
        raise ValueError(f"Unexpected data after the DTU23 {wave} phase grid")

    return integrate_heights(amplitude, phase, 999, wave, integral, excluded, regional)


def _grids(source, long_period):
    from gmeterpy.io.resources import check

    yield Grid(
        latitude=_LAT,
        longitude=_LON,
        exclusion_m=85_000,
        waves=MAJOR,
        files=_ocean_files(check("dtu23", source)),
        integrate=_integrate,
        open_file=_open_ascii,
    )
    if long_period is not None:
        yield re14_grid(long_period)


def dtu23_harmonics(
    source,
    *,
    point,
    latitude_deg,
    longitude_deg,
    height_above_sea_m,
    long_period=None,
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
    """Calculate station gravity harmonics from DTU23 ocean elevations.

    Compute the eight principal diurnal and semidiurnal BLQ waves. Supply
    RE14 explicitly to include Mm, Mf and Ssa. Reuse the station solution
    at UTC epochs with `ocean_loading` or export it with
    `gmeterpy.io.BLQTable.from_gravity`.

    Parameters
    ----------
    source : str or path-like
        Original DTU23_OceanTide.zip [1]_, available from
        ``gmeterpy-data fetch dtu23`` under CC BY-NC 4.0. The archive
        is verified offline by SHA-256 and read without extracting it.
    point : str
        Single-line BLQ station name without commas, the position marker
        ``lon/lat`` or a leading ``$$``.
    latitude_deg, longitude_deg : float
        WGS84 latitude in degrees north (±66 inland, ±85 with `coastline`)
        and longitude in degrees east (±180). The geodetic angles locate
        the station on the integration sphere.
    height_above_sea_m : float
        Nonnegative sensor height in metres above the water reference
        used for direct attraction. This may differ from ellipsoidal height.
    long_period : str or path-like, optional
        Local NASA RE14 archive [2]_ from ``gmeterpy-data fetch re14``.
        The default keeps only DTU23 waves. See `got55_harmonics` for
        the long-period grid and conventions.
    recorded_elevation_m : float, optional
        Elevation in metres for checking GABL records. Defaults to the
        sensor height. BLQ stores only the sensor height.
    coastline : str or path-like, optional
        Use a GSHHG 2.3.7 full-resolution level 1 coastline from 60° S
        northward or SCAR ADD v7.12 or v7.13 high-resolution coastline
        polygons farther south. Supply the ZIP or extracted SHP with
        matching DBF for SCAR. The site must lie on mapped land. Without
        a coastline, wet DTU23 nodes within 85 km or RE14 nodes within
        94 km require regional refinement.
    local_shoreline : str or path-like, optional
        WGS84 GeoJSON land polygons covering the local disk. Supply
        with `coastline` and `local_radius_m`. The remaining
        area in the disk is treated as tidal water.
    tide_gauge : str or path-like, optional
        CSV of observed levels in metres at UTC epochs spanning at least
        365 days within final IERS B, or amplitudes in metres and
        Greenwich lags in degrees. See `eot20_harmonics` for the file
        format, screening and gauge fit assumptions.
    local_radius_m : float, optional
        Radius of the surveyed disk in metres (0, 40,000]. Choose a
        disk represented by the gauge if one is supplied. Omit the
        local inputs to keep the regional or inland solution.
    local_integration : {"height", "full"}, optional
        The default ``"height"`` mode requires a gauge for local work
        and replaces only the height increment of the supplied waves.
        With ``"full"``, supply both shorelines and the radius to recompute
        attraction and elastic loading for every wave in the disk.
        Optional gauge heights are uniform for the supplied principal
        waves. Other waves use the nearest supported atlas heights.
        See `eot20_harmonics` for the integration and its limitations.
    spherical_harmonic_degree : int, optional
        Maximum degree and order for a finite spherical harmonic sum,
        0 to 2,879 inclusive, or at most 1,079 with RE14.
        By default use spatial convolution. A supplied degree applies
        to the global sea-level response. The height adjustment and
        regional and local terms remain spatial. Check convergence
        across degrees, especially near abrupt changes in ocean height.
    mass_policy : {"native", "wet"}, optional
        Keep the published heights by default. With ``"wet"``, subtract
        each constituent's area-weighted complex mean over the wet nodes
        of its source grid, including the separate RE14 grid when used.
        Apply the same offset to regional and local atlas samples.
        Gauge heights are unchanged. See `eot20_harmonics` for the assumptions.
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
        Downward gravity coefficients in µGal for Q1, O1, P1, K1, N2,
        M2, S2 and K2, followed by Mm, Mf and Ssa if RE14 was supplied.
        Sources include SHA-256 digests of the compressed DTU23 members.
        Regional results include the maximum sampling distance in km.

    Raises
    ------
    TypeError
        For a non-integer spherical harmonic degree or non-boolean
        `diagnostics` option.
    OSError
        If an input cannot be read.
    ValueError
        If the local mode, mass policy or degree is unsupported, or
        the atlas release, grid, geometry, shoreline or gauge inputs
        are invalid. Also raised for incomplete local inputs, an
        unresolved disk or missing samples.

    Notes
    -----
    DTU23 provides a 1/16° mesh with two half-weight Greenwich columns.
    Amplitudes in cm and Greenwich lags g in degrees give complex heights
    A exp(−i g) after converting g to radians. S1 and M4 have no
    standard BLQ columns and are excluded. No minor tides are inferred.

    DTU23 can include supported nodes on inland water bodies. The
    exclusion check uses the atlas mask for every wave, even at inland
    stations. Supply a coastline to replace nearby water with the
    regional land and sea mask. Beyond the regional mesh the native
    DTU23 mask remains in effect.

    Use the same 6,371 km sphere, water density of 1,027 kg/m³, surface
    Wang PREM response in the CE frame and finite-height Newtonian
    attraction as `eot20_harmonics`. The regional mesh replaces the atlas
    inside 40 km and tapers to zero at 80 km. Water beneath floating ice
    is omitted. In full mode the detailed shoreline applies to RE14
    as well, with heights sampled on its own grid. In height mode
    RE14 retains the regional solution.

    References
    ----------
    .. [1] Andersen, O. B. (2023), DTU23 Global Ocean Tide model, v1.
       https://doi.org/10.11583/DTU.23828874.v1
    .. [2] Ray and Erofeeva (2014), Long-period tidal variations in
       the length of day. https://doi.org/10.1002/2013JB010830

    Examples
    --------
    Prepare the local archives with ``gmeterpy-data fetch dtu23 gshhg``.

    >>> from gmeterpy.io.resources import check
    >>> from gmeterpy.models.ocean_loading import dtu23_harmonics
    >>> site = dtu23_harmonics(  # doctest: +SKIP
    ...     check("dtu23"), point="110A", latitude_deg=55.855,
    ...     longitude_deg=37.516, height_above_sea_m=153,
    ...     coastline=check("gshhg"),
    ... )
    >>> len(site.constituents)  # doctest: +SKIP
    8
    """
    return integrate_station(
        _grids(source, long_period),
        model="DTU23" if long_period is None else "DTU23 + RE14",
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
