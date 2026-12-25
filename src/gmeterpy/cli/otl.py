"""Calculate ocean tide loading harmonics for a gravity station."""

import argparse
import csv
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from gmeterpy.io import BLQTable, write_blq
from gmeterpy.models.ocean_loading import (
    OceanLoadingHarmonics,
    dtu23_harmonics,
    eot20_harmonics,
    fes2022b_harmonics,
    got55_harmonics,
)


@dataclass(frozen=True)
class _Model:
    harmonics: Callable[..., OceanLoadingHarmonics]
    description: str
    comments: tuple[str, ...] = ()
    supports_coastline: bool = False
    supports_local_attraction: bool = False
    supports_long_period: bool = False


_MODELS = {
    "eot20": _Model(
        harmonics=eot20_harmonics,
        description=(
            "Supply EOT20.zip, ocean_tides.zip or the ocean_tides directory. "
            "EOT20 uses FES2014 poleward of ±66°."
        ),
        comments=(
            "Ocean heights from https://doi.org/10.17882/79489",
            "Water density 1027 kg/m^3",
        ),
        supports_coastline=True,
        supports_local_attraction=True,
    ),
    "dtu23": _Model(
        harmonics=dtu23_harmonics,
        description=(
            "Supply DTU23_OceanTide.zip (CC BY-NC 4.0). Nearby inland water "
            "may require --coastline. Add --long-period re14_longperiodtides.tar for Mm, Mf and Ssa."
        ),
        comments=(
            "Q1 O1 P1 K1 N2 M2 S2 K2 from DTU23, O. B. Andersen (2023)",
            "CC BY-NC 4.0, https://doi.org/10.11583/DTU.23828874.v1",
            "Water density 1027 kg/m^3",
        ),
        supports_coastline=True,
        supports_local_attraction=True,
        supports_long_period=True,
    ),
    "fes2022b": _Model(
        harmonics=fes2022b_harmonics,
        description=(
            "Supply the non-extrapolated AVISO ocean_tide_20241025 directory "
            "with all eleven BLQ waves (.nc.xz or .nc), including Mm, Mf and Ssa."
        ),
        comments=("Water density 1027 kg/m^3",),
        supports_coastline=True,
        supports_local_attraction=True,
    ),
    "got5.5": _Model(
        harmonics=got55_harmonics,
        description=(
            "Supply GOT5.5.tar.gz. Add --long-period re14_longperiodtides.tar "
            "for Mm, Mf and Ssa."
        ),
        comments=(
            "Q1 O1 P1 K1 N2 M2 S2 K2 from GOT5.5, R. D. Ray, NASA GSFC",
            "https://earth.gsfc.nasa.gov/geo/data/ocean-tide-models",
            "Water density 1027 kg/m^3",
        ),
        supports_coastline=True,
        supports_local_attraction=True,
        supports_long_period=True,
    ),
}


def _write_diagnostics(stream, site, credits):
    """Write one CSV row per supplied wave in station coefficient order."""
    fields = (
        "surface_attraction_uGal",
        "elastic_uGal",
        "height_increment_uGal",
        "removed_inner_height_uGal",
        "local_attraction_uGal",
        "wet_mean_cm",
        "applied_mean_cm",
        "mass_residual_cm",
    )
    extra = ()
    if any(row.local_source is not None for row in site.diagnostics):
        extra = ("local_source", "max_local_extrapolation_km")
        fields += (
            "local_surface_attraction_uGal",
            "local_elastic_uGal",
            "local_height_increment_uGal",
        )

    writer = csv.writer(stream)
    writer.writerow(
        [
            "point",
            "latitude_deg",
            "longitude_deg",
            "height_above_sea_m",
            "model",
            "method",
            "mass_policy",
            "constituent",
            "wet_fraction",
            "max_extrapolation_km",
            *extra,
            *(
                f"{name}_{part}"
                for name in (*fields, "gravity_uGal")
                for part in ("real", "imag")
            ),
            "attribution",
        ]
    )

    for row, coefficient in zip(site.diagnostics, site.coefficients_uGal, strict=True):
        terms = [getattr(row, field) for field in fields]
        writer.writerow(
            [
                site.point,
                site.latitude_deg,
                site.longitude_deg,
                site.height_above_sea_m,
                site.model,
                site.method,
                site.mass_policy,
                row.constituent,
                row.wet_fraction,
                row.max_extrapolation_km,
                *(getattr(row, field) for field in extra),
                *(part for z in (*terms, coefficient) for part in (z.real, z.imag)),
                " ".join((*credits, *site.attribution)),
            ]
        )


def main(argv=None):
    """Calculate ocean tide loading for one station and write gravity BLQ.

    Select the ocean tide model explicitly. Each model interprets its own
    local files and determines which constituents and sites it supports.
    The resulting file can be reused with ``gabl --ocean-blq``.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments after the command name. By default, parse the process
        command line. Specify ``--model`` (``eot20``, ``got5.5``, ``dtu23`` or
        ``fes2022b``), a local atlas path, a new output path, the station name,
        WGS84 coordinates in degrees and sensor height in metres above
        the water reference. FES2022b supplies all eleven native waves.
        For GOT5.5 and DTU23, add ``--long-period`` with the RE14 archive
        to include Mm, Mf and Ssa. Supply ``--coastline`` to refine nearby
        water loads at stations within ±85°. Use GSHHG 2.3.7 full-resolution
        level 1 from 60° S northward and SCAR ADD v7.12 or v7.13 high-resolution
        coastline polygons south of 60° S. Supply the provider ZIP or
        extracted SHP. SCAR also requires the matching DBF surface table
        in the same directory. Without a coastline only inland sites
        within ±66° are supported.

        By default the global load is integrated by spatial convolution.
        Use ``--spherical-harmonics DEGREE`` to sum the global sea-level
        response through a specified degree and order. The maximum is
        1,439 for EOT20 and GOT5.5, 2,879 for DTU23, 5,399 for FES2022b
        and 1,079 for any combination with RE14. The height adjustment,
        regional integration and local attraction remain spatial.

        Keep native atlas heights by default. Use ``--mass-policy wet``
        to subtract each wave's complex mean over the full wet area of
        its source grid. Gauge heights remain unchanged.

        Supply ``--diagnostics FILE.csv`` to save integration details
        alongside the BLQ file. Both paths must be new and distinct.

        With ``--coastline``, supply ``--local-shoreline`` (WGS84 GeoJSON
        land polygons) and ``--local-radius`` (metres, positive and at most
        40,000) for local integration. The default ``height`` mode requires
        ``--tide-gauge`` and replaces only the height increment for the
        supplied waves. Use ``--local-integration full`` to recompute surface
        attraction, elastic loading and the height increment in the disk
        for every wave. An optional gauge supplies uniform heights for
        selected principal waves. Other waves use the nearest wet atlas nodes.
        All area outside the land polygons in the disk is tidal water.
        Use the header ``time_utc,water_level_m`` for increasing UTC times
        ending in Z and observed levels in metres spanning at least 365
        days within final IERS B. Use ``constituent,amplitude_m,greenwich_lag_deg``
        for water heights in metres and Greenwich lags in degrees.
        See `eot20_harmonics` for sampling and phase conventions.

    Returns
    -------
    None
        The new gravity BLQ file contains upward effects in nm/s² and
        Greenwich lags in degrees. Missing constituents have a phase
        marker of 720°. Header comments identify the integration method,
        water mass policy and source digests. Regional calculations also
        report the largest distance to a source node in kilometres in the
        header and on standard error.
        Local solutions record the integration mode, radius and any
        gauge waves. Height-only solutions include the planar response
        to a metre of water.
        The optional UTF-8 CSV has one row per supplied constituent.
        Its real and imaginary columns give downward gravity effects
        in µGal and complex water heights in cm using Greenwich lags.
        See `OceanLoadingDiagnostic` for the signs of the local terms
        and the definition of the source-grid mass residual.

    Raises
    ------
    SystemExit
        With status 2 for invalid input, unsupported stations or file
        errors, or status 0 when displaying help.

    Examples
    --------
    For an inland station with a sensor 250 m above the sea and a WGS84
    ellipsoidal height of 295 m, run these commands in the shell::

        otl --model eot20 EOT20.zip A.blq --station A --lat 48 --lon 15 --height 250
        gabl DATA --tide-model pygtide --ellipsoidal-height 295 --ocean-blq A.blq

    For a regional calculation with a local shoreline archive::

        otl --model eot20 EOT20.zip ME.blq --station ME --lat 60.2172 --lon 24.3958 --height 55.6 --coastline gshhg.zip

    At Ny-Ålesund use GSHHG. At Syowa use the SCAR land and ice mask::

        otl --model eot20 EOT20.zip NY.blq --station NY --lat 78.929567 --lon 11.865360 --height 43.791 --coastline gshhg.zip
        otl --model eot20 EOT20.zip SYK.blq --station SYK --lat -69.0067347222222 --lon 39.5856919444444 --height 21.492 --coastline antarctic.zip

    Use the two NASA archives for all eleven BLQ constituents::

        otl --model got5.5 GOT5.5.tar.gz 110A.blq --long-period re14_longperiodtides.tar --station 110A --lat 55.855 --lon 37.516 --height 153

    Use the eleven non-extrapolated AVISO FES2022b ocean heights::

        otl --model fes2022b ocean_tide_20241025 110A.blq --station 110A --lat 55.855 --lon 37.516 --height 153

    Calculate the global EOT20 response through degree and order 1,120
    and save the contributions of each wave::

        otl --model eot20 EOT20.zip 110A-sh.blq --spherical-harmonics 1120 --station 110A --lat 55.855 --lon 37.516 --height 153 --diagnostics 110A.csv

    Use local land polygons and a gauge record at the harbour::

        otl --model eot20 EOT20.zip AWI.blq --station AWI --lat 54.17790 --lon 7.89176 --height 2.31 --coastline gshhg.zip --local-shoreline land.geojson --tide-gauge hourly.csv --local-radius 2224

    Recompute the entire local response with atlas heights alone::

        otl --model eot20 EOT20.zip island.blq --station AWI --lat 54.17790 --lon 7.89176 --height 2.31 --coastline gshhg.zip --local-integration full --local-shoreline land.geojson --local-radius 2224
    """
    parser = argparse.ArgumentParser(
        description="Calculate ocean tide loading and write gravity BLQ for gabl --ocean-blq.",
        epilog=(
            "Run 'gmeterpy-data list' for model and shoreline archives. "
            "Without --coastline, use only known inland sites within ±66°. "
            "With --coastline the latitude limit is ±85°. In Antarctica the "
            "station must be on mapped land. The regional calculation omits "
            "water beneath floating ice. Both local modes require --coastline, "
            "--local-shoreline and --local-radius. "
            + " ".join(
                f"{name.upper()} — {model.description}"
                for name, model in _MODELS.items()
            )
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--model",
        required=True,
        type=str.lower,
        choices=_MODELS,
        help="ocean tide model",
    )
    parser.add_argument("source", type=Path, help="local model archive or directory")
    parser.add_argument("output", type=Path, help="new gravity BLQ file")
    parser.add_argument(
        "--diagnostics",
        type=Path,
        metavar="FILE.csv",
        help="write gravity terms, water balance and regional sampling distances "
        "for each constituent to a new CSV file",
    )
    parser.add_argument(
        "--mass-policy",
        choices=("native", "wet"),
        default="native",
        help=(
            "retain atlas heights (native, default) or subtract each wave's "
            "area-weighted complex mean over the source ocean (wet)"
        ),
    )
    parser.add_argument(
        "--spherical-harmonics",
        type=int,
        metavar="DEGREE",
        help=(
            "sum the global sea-level response through this degree and order "
            "(default: spatial convolution). Height and regional terms stay spatial"
        ),
    )
    parser.add_argument(
        "--long-period",
        type=Path,
        metavar="FILE",
        help="add Mm, Mf and Ssa from RE14 to GOT5.5 or DTU23",
    )
    parser.add_argument(
        "--coastline",
        type=Path,
        metavar="FILE",
        help=(
            "regional shoreline ZIP or SHP. South of 60° S use SCAR ADD v7.12 "
            "or v7.13 high-resolution polygons (keep the DBF with the SHP). "
            "Elsewhere use GSHHG 2.3.7 full-resolution L1"
        ),
    )
    parser.add_argument(
        "--local-integration",
        choices=("height", "full"),
        help=(
            "height replaces the height increment for gauge waves (default). "
            "full integrates every wave over the detailed shoreline with "
            "atlas heights and optional gauge data"
        ),
    )
    parser.add_argument(
        "--local-shoreline",
        type=Path,
        metavar="FILE",
        help="GeoJSON land polygons covering the local disk (WGS84 lon, lat)",
    )
    parser.add_argument(
        "--tide-gauge",
        type=Path,
        metavar="FILE",
        help=(
            "CSV with time_utc,water_level_m (UTC times ending in Z, at least "
            "365 days) or constituent,amplitude_m,greenwich_lag_deg"
        ),
    )
    parser.add_argument(
        "--local-radius",
        type=float,
        metavar="M",
        help="radius of the surveyed disk in metres (0 < M <= 40000)",
    )
    parser.add_argument("--station", required=True, help="station name")
    parser.add_argument(
        "--lat", required=True, type=float, help="latitude in degrees north"
    )
    parser.add_argument(
        "--lon", required=True, type=float, help="longitude in degrees east"
    )
    parser.add_argument(
        "--height",
        required=True,
        type=float,
        metavar="M",
        help="sensor height above the water surface in metres",
    )
    args = parser.parse_args(argv)
    model = _MODELS[args.model]
    options = {}
    credits = model.comments
    if args.spherical_harmonics is not None:
        options["spherical_harmonic_degree"] = args.spherical_harmonics

    if args.long_period is not None:
        if not model.supports_long_period:
            parser.error(f"--long-period is unavailable for {args.model}")
        options["long_period"] = args.long_period
        credits += (
            "Mm Mf Ssa from RE14, Ray and Erofeeva (2014), https://doi.org/10.1002/2013JB010830",
        )

    if args.coastline is not None:
        if not model.supports_coastline:
            parser.error(f"--coastline is unavailable for {args.model}")
        options["coastline"] = args.coastline

    local = (args.local_shoreline, args.tide_gauge, args.local_radius)
    if args.local_integration is not None or any(value is not None for value in local):
        if not model.supports_local_attraction:
            parser.error(f"Local attraction is unavailable for {args.model}")
        if args.local_integration == "full":
            if (
                args.coastline is None
                or args.local_shoreline is None
                or args.local_radius is None
            ):
                parser.error(
                    "Full local integration requires --coastline, --local-shoreline and --local-radius"
                )
        elif args.coastline is None or any(value is None for value in local):
            parser.error(
                "Supply --coastline, --local-shoreline, --tide-gauge and --local-radius together"
            )
        options.update(
            local_integration=args.local_integration or "height",
            local_shoreline=args.local_shoreline,
            tide_gauge=args.tide_gauge,
            local_radius_m=args.local_radius,
        )

    for path in (args.output, args.diagnostics):
        if path is None:
            continue
        if path.exists() or path.is_symlink():
            parser.error(f"Output already exists: {path}")
        if not path.parent.is_dir():
            parser.error(f"Missing output directory: {path.parent}")

    if args.diagnostics is not None:
        if args.diagnostics.resolve() == args.output.resolve():
            parser.error("Supply different paths for BLQ and diagnostics")
        options["diagnostics"] = True

    try:
        site = model.harmonics(
            args.source,
            point=args.station,
            latitude_deg=args.lat,
            longitude_deg=args.lon,
            height_above_sea_m=args.height,
            mass_policy=args.mass_policy,
            **options,
        )

        table = BLQTable.from_gravity(site)
        comments = (
            *credits,
            *table.comments,
            "Sensor height above sea in m",
        )
        if site.max_extrapolation_km is not None:
            label = "Maximum regional extrapolation"
            if args.local_integration == "full":
                label = "Maximum regional and local extrapolation"
            comments += (f"{label} {site.max_extrapolation_km:.6f} km",)
        comments += tuple(
            f"SHA256 {name} {digest}" for name, digest in site.source_sha256
        )
        table = replace(table, comments=comments)
        if args.diagnostics is None:
            write_blq(args.output, table)
        else:
            # Create both files exclusively. If writing the pair fails,
            # remove only the new CSV created by this invocation.
            stream = args.diagnostics.open("x", encoding="utf-8", newline="")
            try:
                with stream:
                    _write_diagnostics(stream, site, credits)
                write_blq(args.output, table)
            except (OSError, ValueError, csv.Error):
                args.diagnostics.unlink(missing_ok=True)
                raise
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    if site.max_extrapolation_km is not None:
        print(
            f"{label} at {site.point}: {site.max_extrapolation_km:.3f} km",
            file=sys.stderr,
        )
