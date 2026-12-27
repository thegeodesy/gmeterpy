"""Gravity loading from NASA's GOT5.5 and RE14 ocean elevations."""

import tarfile
from pathlib import PurePosixPath

import numpy as np

from ._atlas import Grid, attribute, integrate_heights, integrate_station
from ._harmonics import MAJOR

_GOT_LAT = np.linspace(-90, 90, 1441)
_GOT_LON = np.arange(2880) / 8
_RE14_LAT = np.linspace(-90, 90, 1081)
_RE14_LON = np.arange(1, 2161) / 6
_LONG_PERIOD = ("MM", "MF", "SSA")

_GOT_FILES = {f"GOT5.5/ocean_tides/{wave.lower()}.nc": wave for wave in MAJOR}
_RE14_FILES = {
    f"RE14_LongPeriodTides/oceantides/{wave.title()}_RE14_oceantide.nc": wave
    for wave in _LONG_PERIOD
}


def _ocean_files(path, members):
    """Stream only the native sea heights from the verified archive."""
    remaining = dict(members)

    # Read the compressed archive in storage order. Seeking in constituent
    # order would decompress the same data repeatedly. Never unpack paths.
    with tarfile.open(path, "r|*", bufsize=1024 * 1024) as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if name not in remaining:
                continue
            if not member.isfile() or member.size > 150_000_000:
                raise ValueError(f"Expected a regular ocean height grid in {name}")

            wave = remaining.pop(name)
            with archive.extractfile(member) as stream:
                raw = stream.read()
            yield wave, PurePosixPath(name).name, raw
            if not remaining:
                return

    raise ValueError(f"Missing ocean height grid: {next(iter(remaining))}")


def _integrate(grid, wave, integral, excluded, regional):
    """Validate the native variables and integrate unmasked ocean heights."""
    if wave in MAJOR:
        latitude, longitude = _GOT_LAT, _GOT_LON
        title = attribute(grid, "Title")
        expected = "GOT5.5 ocean tidal elevations"
    else:
        latitude, longitude = _RE14_LAT, _RE14_LON
        title = attribute(grid, "Name")
        expected = "Model RE14 :: Dynamic long-period ocean tides"

    if title != expected or attribute(grid, "Constituent").upper() != wave:
        raise ValueError(f"Expected {expected} for {wave}")

    # RE14 stores rounded float32 coordinates beginning at 0.1667° E.
    # Validate against the nominal mesh used for the spherical cell areas.
    for axis, unit, values in (
        ("latitude", "degrees north", latitude),
        ("longitude", "degrees east", longitude),
    ):
        field = grid[axis]
        if (
            field.shape != values.shape
            or attribute(field, "units") != unit
            or not np.allclose(field[:], values, atol=5e-5, rtol=0)
        ):
            raise ValueError(f"Unexpected {wave} {axis} grid")

    fields = []
    missing = np.float32(9.96921e36)
    for name, unit in (("amplitude", "cm"), ("phase", "degrees")):
        field = grid[name]
        if (
            field.shape != (latitude.size, longitude.size)
            or attribute(field, "units") != unit
            or not np.all(field.attrs["_FillValue"] == missing)
            or "scale_factor" in field.attrs
            or "add_offset" in field.attrs
        ):
            raise ValueError(f"Unexpected {wave} {name} field")
        fields.append(field[:])

    return integrate_heights(*fields, missing, wave, integral, excluded, regional)


def re14_grid(path):
    """Keep the long-period waves on the separate native 1/6° mesh."""
    from gmeterpy.io.resources import check

    return Grid(
        latitude=_RE14_LAT,
        longitude=_RE14_LON,
        exclusion_m=94_000,
        waves=_LONG_PERIOD,
        files=_ocean_files(check("re14", path), _RE14_FILES),
        integrate=_integrate,
    )


def _grids(source, long_period):
    from gmeterpy.io.resources import check

    yield Grid(
        latitude=_GOT_LAT,
        longitude=_GOT_LON,
        exclusion_m=90_000,
        waves=MAJOR,
        files=_ocean_files(check("got5.5", source), _GOT_FILES),
        integrate=_integrate,
    )
    if long_period is not None:
        yield re14_grid(long_period)


def got55_harmonics(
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
    """Calculate station gravity harmonics from GOT5.5 and optional RE14.

    Use the eight principal diurnal and semidiurnal ocean elevations from
    GOT5.5. Supply RE14 explicitly to include Mm, Mf and Ssa.
    Prepare the station once, then predict the additive gravity correction
    at UTC epochs with `ocean_loading` or export it with
    `gmeterpy.io.BLQTable.from_gravity`.

    Parameters
    ----------
    source : str or path-like
        Local NASA GOT5.5.tar.gz [1]_. Supply the original archive returned
        by ``gmeterpy-data fetch got5.5``. Only the non-extrapolated ocean
        elevations in ``ocean_tides`` are integrated.
    point : str
        Single-line station name for the BLQ record. Omit commas, the
        position marker ``lon/lat`` and the comment prefix ``$$``.
    latitude_deg, longitude_deg : float
        WGS84 station latitude in degrees north (±66 inland, ±85 with
        `coastline`) and longitude in degrees east (±180). Geodetic
        coordinates locate the sensor on the integration sphere.
    height_above_sea_m : float
        Nonnegative sensor height in metres above the water reference
        for direct attraction. This can differ from ellipsoidal height.
    long_period : str or path-like, optional
        Original NASA RE14 archive [1]_, [2]_, available with
        ``gmeterpy-data fetch re14``. Only ``oceantides`` is used. The
        default uses only GOT5.5 waves. All supplied archives are checked
        offline against their registered SHA-256 digests and read without
        extracting files.
    recorded_elevation_m : float, optional
        Instrument elevation in metres for checking GABL observations.
        Defaults to the sensor height. BLQ stores only the sensor height.
    coastline : str or path-like, optional
        Regional land mask as a provider ZIP or extracted SHP. Use GSHHG
        2.3.7 full-resolution level 1 north of or at 60° S and SCAR ADD
        v7.12 or v7.13 high-resolution coastline polygons farther south.
        Keep the matching DBF beside an extracted SCAR shapefile. The
        site must lie on mapped land. The default inland calculation
        rejects wet nodes within 90 km (GOT5.5) or 94 km (RE14).
    local_shoreline : str or path-like, optional
        Detailed WGS84 GeoJSON land polygons covering the local disk.
        Supply together with `coastline` and `local_radius_m`.
        All remaining area in the disk is treated as tidal water.
    tide_gauge : str or path-like, optional
        CSV of water levels in metres at UTC epochs spanning at least
        365 days within final IERS B, or of harmonic amplitudes in metres
        and Greenwich phase lags in degrees. See `eot20_harmonics` for
        the shared format, observation screening and fit assumptions.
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
        0 to 1,439 inclusive, or at most 1,079 with RE14.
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
        Downward gravity effects in µGal, in the order Q1, O1, P1, K1,
        N2, M2, S2 and K2, followed by Mm, Mf and Ssa if RE14 was supplied.
        Source digests cover each grid and Earth response input. Regional
        solutions also identify the shoreline and the largest sampling
        distance in kilometres.

    Raises
    ------
    TypeError
        For a non-integer spherical harmonic degree or non-boolean
        `diagnostics` option.
    OSError
        If an input cannot be read.
    ValueError
        If the local mode, mass policy or degree is unsupported, the
        files differ from the registered products, or the station,
        grids, shorelines or gauge data are invalid. Also raised for
        incomplete local inputs, an unresolved disk or missing samples.

    Notes
    -----
    Each atlas is integrated on its own periodic mesh (1/8° and 1/6°
    respectively). Heights in cm and Greenwich lags g in degrees give
    complex heights A exp(−i g), with g converted to radians. A valid
    zero amplitude remains a supported ocean node. No minor tides are
    inferred.

    The spherical convolution uses a 6,371 km sphere, water density
    1,027 kg/m³, finite-height Newtonian attraction and the surface
    Wang PREM response in the CE frame from `gravity_response`. As in
    `eot20_harmonics`, the regional mesh replaces the atlas inside 40 km
    and tapers to zero at 80 km. It omits water beneath floating ice.
    In full mode all three RE14 waves use the detailed shoreline with
    heights sampled from their own grid. In height mode they retain
    the regional calculation. No precomputed load displacement is added.

    References
    ----------
    .. [1] NASA GSFC, Ocean Tide Models, GOT5.5 and RE14.
       https://earth.gsfc.nasa.gov/geo/data/ocean-tide-models
    .. [2] Ray and Erofeeva (2014), Long-period tidal variations in
       the length of day. https://doi.org/10.1002/2013JB010830

    Examples
    --------
    Prepare both local archives with ``gmeterpy-data fetch got5.5 re14``.

    >>> from gmeterpy.io.resources import check
    >>> from gmeterpy.models.ocean_loading import got55_harmonics
    >>> site = got55_harmonics(  # doctest: +SKIP
    ...     check("got5.5"), long_period=check("re14"), point="110A",
    ...     latitude_deg=55.855, longitude_deg=37.516, height_above_sea_m=153,
    ... )
    >>> site.constituents[-3:]  # doctest: +SKIP
    ('MM', 'MF', 'SSA')
    """
    return integrate_station(
        _grids(source, long_period),
        model="GOT5.5" if long_period is None else "GOT5.5 + RE14",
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
