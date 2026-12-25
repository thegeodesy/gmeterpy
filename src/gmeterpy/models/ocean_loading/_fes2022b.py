"""AVISO FES2022b ocean elevations on the non-extrapolated 1/30° grid."""

import lzma
from functools import partial
from pathlib import Path

import numpy as np

from ._atlas import Grid, _netcdf, attribute, integrate_heights, integrate_station
from ._harmonics import MAJOR

_LAT = np.arange(-2700, 2701) / 30
_LON = np.arange(10801) / 30
_WAVES = (*MAJOR, "MM", "MF", "SSA")
_MAX_BYTES = 160_000_000

# SHA-256 of the original NetCDF files in AVISO ocean_tide_20241025 after
# XZ decompression. The extrapolated product has a different water mask.
_SHA256 = {
    "Q1": "c99f42b9b1347b125b5aa464e9024f32ecf09dba1659de4be9bb1cfdd719da59",
    "O1": "9439052f0885fa2e05528e2cc4a5f3cff1e003e039bf752f83ae54219ae7f0c8",
    "P1": "c368fc67bdce3976fff16d5df9437a25e906dcfc5c29a12ae85ef8286f542117",
    "K1": "0473c16dfa048f37b897f7ee24136c7fae2e6ccbfa3cd152a741621212a9b223",
    "N2": "a2100cdb49b48386e9757485452c5e48ab1d96c33eefb6d7b338cd79f603cc73",
    "M2": "8433373716a994bf1203d525ee362c227202f07a67cef62e20a53b662a202788",
    "S2": "061471f0a6508f5563a1f0322a04470c55f35e81d440ae1d25af7a3ecb215790",
    "K2": "8e0ecb971d327715965ee6145ddb85e0c0da3ca55bc428fa2edb1c2b5759d90b",
    "MM": "fafa01aff2babea4ef415c09a48cdbad2f8594af2aa421b1ab13221ca1ccd2dc",
    "MF": "2bdfb647cbd0854ac8ac8505d7db025e8f5fd31c32dd0f5a2ae97acedf11075a",
    "SSA": "d4bd88b2a5e974cb56f58b598165a6d9cb8ffe35b366b35b6c0a94406a812923",
}

_CREDITS = (
    "Generated using AVISO+ Products. Station gravity derived from FES2022b ocean elevations.",
    "The FES2022 Tide product was funded by CNES, produced by LEGOS, NOVELTIS "
    "and CLS and made freely available by AVISO",
    "CNES (2024), https://doi.org/10.24400/527896/A01-2024.004",
    "https://www.aviso.altimetry.fr/fileadmin/documents/data/License_Aviso.pdf",
)


def _read_grid(path):
    """Bound the expanded NetCDF size for both forms of the same file."""
    try:
        with lzma.open(path) if path.suffix == ".xz" else path.open("rb") as stream:
            raw = stream.read(_MAX_BYTES + 1)
    except (lzma.LZMAError, EOFError) as exc:
        raise ValueError(f"Cannot decompress FES2022b grid {path.name}") from exc

    if len(raw) > _MAX_BYTES:
        raise ValueError(f"Unexpected size of FES2022b grid {path.name}")
    return raw


def _integrate(grid, wave, integral, excluded, regional):
    """Read signed lags and the CF missing value, preserving wet zeros."""
    if (
        attribute(grid, "title") != "FES2022 tide elevations"
        or attribute(grid, "product_version") != "b"
    ):
        raise ValueError("Expected FES2022b ocean elevations")

    # The longitude valid_max attribute can be zero. Check the coordinates
    # themselves, including both copies of the Greenwich meridian.
    for name, unit, axis in (
        ("lat", "degrees_north", _LAT),
        ("lon", "degrees_east", _LON),
    ):
        field = grid[name]
        if (
            field.shape != axis.shape
            or attribute(field, "units") != unit
            or not np.allclose(field[:], axis, rtol=0, atol=1e-7)
        ):
            raise ValueError(f"Unexpected FES2022b {name} grid")

    amplitude, phase = grid["amplitude"], grid["phase"]
    missing = np.asarray(amplitude.attrs["_FillValue"]).item()
    for field, unit in ((amplitude, "cm"), (phase, "degrees")):
        description = attribute(field, "long_name").upper()
        if (
            field.shape != (_LAT.size, _LON.size)
            or attribute(field, "units") != unit
            or not description.endswith(f" AT {wave} FREQUENCY")
            or "scale_factor" in field.attrs
            or "add_offset" in field.attrs
            or np.asarray(field.attrs["_FillValue"]).item() != missing
            or not np.isfinite(missing)
            or missing == 0
        ):
            raise ValueError(f"Unexpected FES2022b {wave} field in {unit}")

    return integrate_heights(
        amplitude,
        phase,
        missing,
        wave,
        integral,
        excluded,
        regional,
        lag_range=(-180, 180),
    )


def _grids(source):
    """Check every required filename before calculating any station weights."""
    folder = Path(source)
    if not folder.is_dir():
        raise ValueError("Supply the FES2022b ocean_tide_20241025 directory")

    paths = []
    for wave in _WAVES:
        name = f"{wave.lower()}_fes2022.nc"
        files = [
            path for path in (folder / name, folder / f"{name}.xz") if path.is_file()
        ]
        if len(files) != 1:
            raise ValueError(f"Expected exactly one of {name} or {name}.xz in {folder}")
        paths.append((wave, name, files[0]))

    yield Grid(
        latitude=_LAT,
        longitude=_LON,
        exclusion_m=83_000,
        waves=_WAVES,
        files=((wave, name, _read_grid(path)) for wave, name, path in paths),
        integrate=_integrate,
        open_file=partial(_netcdf, max_bytes=_MAX_BYTES),
        expected_sha256=_SHA256,
    )


def fes2022b_harmonics(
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
    """Calculate eleven station gravity harmonics from FES2022b ocean heights.

    Integrate the non-extrapolated ocean elevations once per sensor. Use
    `ocean_loading` for the additive correction at UTC epochs or export
    the result with `gmeterpy.io.BLQTable.from_gravity`.

    Parameters
    ----------
    source : str or path-like
        Directory containing the AVISO ``ocean_tide_20241025`` grids [1]_.
        Supply exactly one original ``.nc.xz`` or unpacked ``.nc`` per BLQ
        constituent, for example ``m2_fes2022.nc.xz``. Other waves are
        ignored. Files are checked offline against the SHA-256 of each
        NetCDF grid. AVISO registration and download are separate steps.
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
    recorded_elevation_m : float, optional
        Elevation in metres for checking GABL records. Defaults to the
        sensor height. BLQ stores only the sensor height.
    coastline : str or path-like, optional
        GSHHG 2.3.7 full-resolution level 1 from 60° S northward or SCAR
        ADD v7.12 or v7.13 high-resolution coastline polygons farther
        south. Supply the ZIP or extracted SHP with matching DBF for
        SCAR. Required if a wet node lies within 83 km or the station
        is beyond ±66°. The station must lie on mapped land.
    local_shoreline : str or path-like, optional
        WGS84 GeoJSON land polygons within the local disk. The remaining
        area is treated as tidal water. Supply together with `coastline`
        and `local_radius_m`.
    tide_gauge : str or path-like, optional
        CSV of water levels in metres at UTC epochs spanning at least
        365 days within final IERS B, or amplitudes in metres and
        Greenwich lags in degrees. See `eot20_harmonics` for the format
        and the assumptions of the gauge fit.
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
        0 to 5,399 inclusive.
        By default use spatial convolution. A supplied degree applies
        to the global sea-level response. The height adjustment and
        regional and local terms remain spatial. Check convergence
        across degrees, especially near abrupt changes in ocean height.
    mass_policy : {"native", "wet"}, optional
        Keep the published heights by default. With ``"wet"``, subtract
        each constituent's area-weighted complex mean over the wet nodes
        of its source grid.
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
        Complex downward gravity effects in µGal for Q1, O1, P1, K1, N2,
        M2, S2, K2, Mm, Mf and Ssa, including source credits and NetCDF
        digests. Regional results report the largest distance to a source
        node in kilometres.

    Raises
    ------
    TypeError
        For a non-integer spherical harmonic degree or non-boolean
        `diagnostics` option.
    OSError
        If an input cannot be read.
    ValueError
        If the local mode, mass policy or degree is unsupported, any
        file is missing, duplicated or differs from the supported
        release, or the geometry, coastline or gauge data are invalid.
        Also raised for incomplete local inputs, an unresolved disk or
        missing samples.

    Notes
    -----
    Each 1/30° grid contains amplitudes A in cm and signed Greenwich
    lags g in degrees. Use A exp(−i g) with g converted to radians.
    The fill mask distinguishes land from wet nodes of zero amplitude.
    Both Greenwich columns receive half weight. No additional equilibrium,
    minor or load tide is added.

    Use the same 6,371 km sphere, water density of 1,027 kg/m³, surface
    Wang PREM response in the CE frame and finite-height attraction as
    `eot20_harmonics`. The regional mesh replaces the atlas inside 40 km
    and tapers to zero at 80 km. Water beneath floating ice is omitted.
    Mm, Mf and Ssa always use FES2022b heights, with the detailed
    shoreline in full mode and the regional mesh in height mode.

    References
    ----------
    .. [1] CNES (2024), FES2022 (Finite Element Solution) Ocean Tide.
       https://doi.org/10.24400/527896/A01-2024.004

    Examples
    --------
    With the eleven AVISO files in a local directory, prepare an inland
    station 153 m above the water reference.

    >>> from gmeterpy.models.ocean_loading import fes2022b_harmonics
    >>> site = fes2022b_harmonics(  # doctest: +SKIP
    ...     "ocean_tide_20241025", point="110A", latitude_deg=55.855,
    ...     longitude_deg=37.516, height_above_sea_m=153,
    ... )
    >>> len(site.constituents)  # doctest: +SKIP
    11
    """
    return integrate_station(
        _grids(source),
        model="FES2022b",
        attribution=_CREDITS,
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
