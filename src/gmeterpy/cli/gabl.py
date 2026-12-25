#!/usr/bin/env python

"""Fit GABL drops and reduce an occupation with independent gravity corrections."""

import argparse
import configparser
import math
import sys
from contextlib import chdir
from pathlib import Path

from astropy import units as u

from gmeterpy.corrections import get_polar_motion
from gmeterpy.corrections.tides.prolet import PROLET_OCEAN_MODES, prolet
from gmeterpy.io import read_blq
from gmeterpy.meters.gabl import corrections
from gmeterpy.meters.gabl.core import GABLProject
from gmeterpy.models.ocean_loading._admittance import (
    ADMITTANCE_MODES,
    resolve_admittance,
)

_GROUPS = {
    "series": ["azimuth", "seance", "series"],
    "seance": ["azimuth", "seance"],
    "azimuth": ["azimuth"],
}
_IERS = ("final", "rapid", "predicted")
_CHOICES = {
    "tide_model": ("prolet", "pygtide"),
    "prolet_ocean": PROLET_OCEAN_MODES,
    "polar_model": ("legacy", "iers"),
    "tide_iers": _IERS,
    "ocean_iers": _IERS,
    "ocean_admittance": ADMITTANCE_MODES,
    "polar_iers": _IERS,
    "reject_by": _GROUPS,
    "mean_by": _GROUPS,
}


def _config_defaults(path):
    config = configparser.ConfigParser()
    with path.open() as stream:
        config.read_file(stream)

    defaults = {}
    for option, value in config.items("ProjectParams"):
        key = option.replace("-", "_")
        if key == "plot_residuals":
            value = config.getboolean("ProjectParams", option)
        elif key in ("tide", "ocean_blq"):
            value = path.parent / value
        defaults[key] = value

    if "timedelta" in defaults:
        defaults.setdefault("timezone", defaults.pop("timedelta"))
    return defaults


def _parse_args(argv):
    conf_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    conf_parser.add_argument(
        "-c", "--conf_file", help="ProjectParams INI file", metavar="FILE", type=Path
    )
    config_args, remaining = conf_parser.parse_known_args(argv)

    parser = argparse.ArgumentParser(
        description="Process GABL drops and write occupation reports.",
        parents=[conf_parser],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  gabl DATA --tide tide.dat --prolet-ocean embedded
  gabl DATA --tide tide.dat --prolet-ocean separate
  gabl DATA --tide tide.dat --prolet-ocean separate --ocean-blq site.blq
  gabl DATA --tide tide.dat --prolet-ocean replay
  gabl DATA --tide-model pygtide --polar-model iers --ellipsoidal-height 280
  gabl DATA --tide-model pygtide --ellipsoidal-height 280 --ocean-blq site.blq

Check how PROLET BODY was predicted. Historical replay can count loading twice.
PyGTide and offline polar motion require the WGS84 ellipsoidal height.
BLQ gravity uses the sensor height above the water reference.
Use otl to prepare a gravity BLQ file from a local ocean tide model.
The reports include ocean_loading.json with the active correction source.
Each model uses final IERS B by default. Rapid permits observed IERS A
values. Predicted also permits forecasts.""",
    )
    parser.add_argument(
        "path", type=Path, help="directory containing the GABL sessions"
    )

    station = parser.add_argument_group("station")
    station.add_argument("--station", default="", help="station name")
    station.add_argument("--station-id", default="0000", help="station identifier")
    station.add_argument("--lat", type=float, help="geodetic latitude in degrees north")
    station.add_argument("--lon", type=float, help="longitude in degrees east")
    station.add_argument(
        "--elev",
        type=float,
        help="elevation above sea level in metres for the pressure correction",
    )
    station.add_argument(
        "--ellipsoidal-height",
        type=float,
        metavar="M",
        help="height above the WGS84 ellipsoid in metres for PyGTide or IERS polar motion",
    )
    station.add_argument(
        "--timezone",
        type=float,
        default=0.0,
        help="instrument time minus UTC in hours (default 0)",
    )
    station.add_argument(
        "--baro-factor",
        type=float,
        default=0.3,
        help="barometric admittance in µGal/mmHg (default 0.3)",
    )

    parser.add_argument("--meter-type", default="GBL-M", help="gravimeter type")
    parser.add_argument("--meter-sn", default="001", help="gravimeter serial number")

    models = parser.add_argument_group("corrections")
    models.add_argument(
        "--tide",
        type=Path,
        metavar="FILE",
        help="UTC PROLET file. Declare --prolet-ocean when using BODY. "
        "With PyGTide only the Ocean column is used.",
    )
    models.add_argument(
        "--tide-model",
        choices=_CHOICES["tide_model"],
        default="prolet",
        help="solid Earth tide source (default prolet)",
    )
    models.add_argument(
        "--prolet-ocean",
        choices=_CHOICES["prolet_ocean"],
        help="Use embedded for BODY with loading, separate for BODY without "
        "loading plus Ocean or BLQ, or replay for the historical BODY and "
        "Ocean pair even if they overlap.",
    )
    models.add_argument(
        "--ocean-blq",
        type=Path,
        metavar="FILE",
        help="predict ocean loading from gravity or gravity+tilt BLQ. "
        "With PROLET BODY this requires --prolet-ocean separate.",
    )
    models.add_argument(
        "--ocean-admittance",
        choices=_CHOICES["ocean_admittance"],
        help="auto (default) uses full with all eight principal waves and "
        "at least one of Mm, Mf or Ssa, short with just the eight, and off "
        "otherwise. Choose off for supplied waves only, short for 263 lines "
        "plus supplied long periods, or full for 342 lines",
    )
    models.add_argument(
        "--ocean-station",
        metavar="NAME",
        help="exact BLQ station label (required for a multi-station file)",
    )
    models.add_argument(
        "--ocean-height",
        type=float,
        metavar="M",
        help="sensor height above the water reference in metres if absent from BLQ",
    )
    models.add_argument(
        "--ocean-recorded-elevation",
        type=float,
        metavar="M",
        help="expected GABL elevation in metres if it differs from the BLQ sensor "
        "height. This check leaves the pressure correction unchanged.",
    )
    models.add_argument(
        "--polar-model",
        choices=_CHOICES["polar_model"],
        default="legacy",
        help="historical automatic pole lookup (default) or offline IERS poles "
        "with geocentric station geometry",
    )
    models.add_argument(
        "--tide-iers",
        choices=_CHOICES["tide_iers"],
        help="UT1 data permitted for PyGTide (default final)",
    )
    models.add_argument(
        "--ocean-iers",
        choices=_CHOICES["ocean_iers"],
        help="UT1 data permitted for --ocean-blq (default final)",
    )
    models.add_argument(
        "--polar-iers",
        choices=_CHOICES["polar_iers"],
        help="pole data permitted for --polar-model iers (default final)",
    )

    processing = parser.add_argument_group("processing")
    processing.add_argument(
        "--tdb", type=int, default=0, help="discard initial samples per drop"
    )
    processing.add_argument(
        "--tda", type=int, default=0, help="discard final samples per drop"
    )
    processing.add_argument(
        "--sigma", type=float, default=3.0, help="rejection level (default 3)"
    )
    processing.add_argument(
        "--reject-by",
        type=str.lower,
        choices=_CHOICES["reject_by"],
        default="series",
        help="group drops for screening (default series)",
    )
    processing.add_argument(
        "--mean-by",
        type=str.lower,
        choices=_CHOICES["mean_by"],
        default="series",
        help="group drops for averaging (default series)",
    )
    processing.add_argument(
        "--drop-model", default="OLS", help="regression model for fitting drops"
    )
    processing.add_argument("--plot-residuals", action="store_true")

    if config_args.conf_file:
        try:
            parser.set_defaults(**_config_defaults(config_args.conf_file))
        except (OSError, ValueError, configparser.Error) as exc:
            parser.error(str(exc))

    args = parser.parse_args(remaining)
    _validate_args(parser, args)
    return parser, args


def _validate_args(parser, args):
    # argparse type-converts string defaults but skips its choices check.
    for key, choices in _CHOICES.items():
        value = getattr(args, key)
        if value is not None and value not in choices:
            parser.error(f"invalid {key} in ProjectParams: {value!r}")

    if args.tide_model == "prolet" and args.tide is None:
        parser.error("supply --tide FILE or select --tide-model pygtide")
    if args.tide is not None and not args.tide.is_file():
        parser.error(f"PROLET file not found: {args.tide}")
    if args.tide_iers and args.tide_model != "pygtide":
        parser.error("--tide-iers requires --tide-model pygtide")
    if args.polar_iers and args.polar_model != "iers":
        parser.error("--polar-iers requires --polar-model iers")

    if args.ocean_blq is None:
        for key in (
            "ocean_admittance",
            "ocean_station",
            "ocean_height",
            "ocean_recorded_elevation",
            "ocean_iers",
        ):
            if getattr(args, key) is not None:
                parser.error(f"--{key.replace('_', '-')} requires --ocean-blq")
    else:
        if args.tide_model == "pygtide" and args.tide is not None:
            parser.error(
                "with PyGTide choose either --tide or --ocean-blq for ocean loading"
            )
        if not args.ocean_blq.is_file():
            parser.error(f"BLQ file not found: {args.ocean_blq}")
        if args.ocean_admittance is None:
            args.ocean_admittance = "auto"

    height = args.ellipsoidal_height
    if args.tide_model == "pygtide" or args.polar_model == "iers":
        if height is None or not math.isfinite(height):
            parser.error("supply a finite --ellipsoidal-height in metres")
        if args.tide_model == "pygtide" and not -500 <= height <= 5000:
            parser.error(
                "PyGTide requires --ellipsoidal-height between -500 and 5000 m"
            )
    if not math.isfinite(args.timezone):
        parser.error("--timezone must be a finite number of hours")
    if not args.path.is_dir():
        parser.error(f"GABL directory not found: {args.path}")

    if args.tide_model == "pygtide":
        if args.prolet_ocean is not None:
            parser.error("--prolet-ocean applies only to PROLET BODY")
    elif args.ocean_blq is not None and args.prolet_ocean != "separate":
        parser.error(
            "PROLET BODY with --ocean-blq requires --prolet-ocean separate. "
            "First confirm that BODY excludes ocean loading."
        )
    elif args.prolet_ocean is None:
        parser.error(
            "Declare --prolet-ocean embedded if BODY includes loading or separate "
            "if it excludes loading. Use replay only to reproduce the historical "
            "BODY and Ocean pair, which may count loading twice."
        )


def _file_term(project, path, component, *, ocean_loading=None):
    samples = prolet(path, which=component, ocean_loading=ocean_loading)
    if (
        samples.index.min() > project.index.min()
        or samples.index.max() < project.index.max()
    ):
        raise ValueError(f"PROLET {component} samples must cover all UTC drop times")
    return samples


def _blq_harmonics(args):
    """Select and validate one gravity solution before fitting the drops."""
    if args.ocean_blq is None:
        return None

    table = read_blq(args.ocean_blq)
    if "gravity_up" not in table.components:
        raise ValueError("--ocean-blq requires a gravity or gravity+tilt table")
    if len(table.stations) > 1 and args.ocean_station is None:
        raise ValueError("Select a BLQ station with --ocean-station NAME")
    if args.ocean_height is None and any(
        site.height_m is None and args.ocean_station in (None, site.name)
        for site in table.stations
    ):
        raise ValueError("Supply --ocean-height M for a BLQ station without height")

    harmonics = table.gravity_harmonics(
        args.ocean_station,
        height_above_sea_m=args.ocean_height,
        recorded_elevation_m=args.ocean_recorded_elevation,
    )
    resolve_admittance(harmonics.constituents, args.ocean_admittance)
    return harmonics


def _report_sources(project):
    """Report the active station solution and actual IERS quality for each model."""
    for name in ("c_tide", "c_ocean", "c_polar"):
        if name not in project.corrections:
            continue
        metadata = project.quantity(name).info.meta
        if not metadata or "earth_orientation" not in metadata:
            continue

        if name == "c_ocean":
            print(
                f"c_ocean uses BLQ station {metadata['point']!r}, "
                f"model {metadata['model']}, sensor height "
                f"{metadata['height_above_sea_m']:g} m, "
                f"water mass policy {metadata['mass_policy']}, "
                f"waves {', '.join(metadata['constituents'])}.",
                file=sys.stderr,
            )
            print(f"BLQ SHA-256 {metadata['source_sha256']['blq']}", file=sys.stderr)
            if metadata["requested_admittance"] == "auto":
                print(
                    f"Automatic ocean admittance selected {metadata['admittance']}.",
                    file=sys.stderr,
                )
            if metadata["admittance"] != "off":
                print(
                    f"Ocean admittance {metadata['admittance']}, "
                    f"{metadata['line_count']} lines, {metadata['potential_catalogue']}, "
                    f"{metadata['nodal']}.",
                    file=sys.stderr,
                )
                if metadata["ssa_inferred"]:
                    print(
                        "Ssa inferred from the supplied long periods.", file=sys.stderr
                    )

        status = metadata["earth_orientation"]["status"]
        print(f"{name} uses {status} IERS data.", file=sys.stderr)


def _process(args):
    harmonics = _blq_harmonics(args)

    meta = {"sid": args.station_id, "baro_factor": args.baro_factor}
    # Preserve session labels for the single-station check unless overridden.
    if args.station:
        meta["station"] = args.station
    if args.lat is not None:
        meta["lat"] = args.lat
    if args.lon is not None:
        meta["lon"] = args.lon
    if args.elev is not None:
        meta["height"] = args.elev

    project = GABLProject.load(args.path, add_to_meta=meta, timezone=args.timezone)
    if not project.get_drops(accepted=False):
        raise ValueError(f"No GABL drops found in {args.path}")
    project.proc_drops(args.tdb, args.tda, model=args.drop_model)

    if args.tide_model == "pygtide" or args.polar_model == "iers":
        station = dict(
            time="time",
            latitude="lat",
            longitude="lon",
            ellipsoidal_height=args.ellipsoidal_height * u.m,
        )

    if args.tide_model == "pygtide":
        project.set_correction(
            "c_tide",
            corrections.solid_earth_tide,
            **station,
            earth_orientation=args.tide_iers or "final",
        )
    else:
        body = _file_term(project, args.tide, "solid", ocean_loading=args.prolet_ocean)
        project.set_correction("c_tide", body)

        if args.prolet_ocean == "replay":
            print(
                "Historical PROLET replay uses BODY and Ocean together. "
                "This may count ocean loading twice.",
                file=sys.stderr,
            )
        elif args.prolet_ocean == "separate":
            print("PROLET BODY declared to exclude ocean loading.", file=sys.stderr)

    if args.prolet_ocean == "embedded":
        print("Ocean loading included in PROLET BODY only.", file=sys.stderr)
    elif harmonics is not None:
        project.set_correction(
            "c_ocean",
            corrections.ocean_loading,
            time="time",
            latitude="lat",
            longitude="lon",
            elevation="height",
            harmonics=harmonics,
            earth_orientation=args.ocean_iers or "final",
            admittance=args.ocean_admittance,
        )
    elif args.tide is not None:
        project.set_correction("c_ocean", _file_term(project, args.tide, "ocean"))
    else:
        print(
            "Ocean loading omitted. Supply --ocean-blq FILE or --tide FILE.",
            file=sys.stderr,
        )

    if args.polar_model == "iers":
        project.set_correction(
            "c_polar",
            corrections.polar_motion,
            **station,
            earth_orientation=args.polar_iers or "final",
        )
    else:
        xp, yp = get_polar_motion(project.data.jd.to_numpy())
        project.add_quantity_column("xp", xp)
        project.add_quantity_column("yp", yp)

    _report_sources(project)
    project.filter(by=_GROUPS[args.reject_by], sigma=args.sigma)
    project.mean(by=_GROUPS[args.mean_by])
    project._set.proc()
    return project


def main(argv=None):
    """Process a GABL occupation and write reports in its data directory.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments after the executable name. Defaults to the command line.
        Use ``--help`` to list the options. Values from ``[ProjectParams]``
        accept option names with hyphens or underscores. CLI options take
        precedence. Relative PROLET and BLQ paths in the INI file are
        resolved beside that file.

    Returns
    -------
    None
        Writes the standard GABL reports and any requested residual plots.
        Reports use UTC and express gravity and corrections in µGal.
        Each run writes ``ocean_loading.json`` beside the tables, including
        the ocean source, UTC span and report checksums. For a BLQ
        prediction it also records the station, coefficients, input
        digests, prediction settings and IERS data. A short summary
        remains available on standard error.

    Raises
    ------
    SystemExit
        With status 2 for invalid arguments or an unavailable correction.
        Help exits with status 0.
    OSError
        If the report files cannot be written or read for hashing.

    Notes
    -----
    With PROLET BODY, declare the ocean loading treatment using
    ``--prolet-ocean`` or ``prolet_ocean`` in the INI file. Choose
    ``embedded`` to use BODY alone if it includes loading. Choose
    ``separate`` if BODY excludes loading. GABL then adds the file's Ocean
    column or replaces it with a BLQ prediction. Historical ``replay``
    adds BODY and Ocean from the same file even if they overlap. Only
    ``separate`` allows a BLQ file with BODY.

    Selecting PyGTide replaces BODY. With PyGTide, choose a PROLET file
    for its Ocean column, a gravity BLQ file for prediction, or neither
    to omit ocean loading. The polar motion source is independent.

    BLQ gravity is positive upward with Greenwich phase lags. The model
    evaluates the station response at each UTC drop and adds the resulting
    correction once before screening. Tilt rows are ignored. Select the
    full station label with ``--ocean-station`` for a multi-site file.
    Check the station coordinates and sensor height above the water
    reference. Use ``--ocean-height`` for a missing height and
    ``--ocean-recorded-elevation`` when the GABL elevation differs.
    Neither option changes the elevation used to correct pressure.

    For BLQ, ``--ocean-admittance auto`` is the default. With all eight
    principal waves and at least one of Mm, Mf or Ssa it selects ``full``.
    With the eight alone it selects ``short``. Missing any principal wave
    selects ``off``. Use ``--ocean-admittance off`` to reproduce the previous
    supplied-wave calculation. The report records both the requested
    and the effective mode. Explicit expansion requests require sufficient
    input waves.

    The ``short`` mode interpolates the eight principal diurnal and
    semidiurnal waves to 263 lines and retains supplied long periods.
    The ``full`` mode also interpolates 79 long-period lines.
    This can infer seasonal and 18.6-year signals. In both modes expanded
    bands contain explicit nodal satellites. Missing BLQ waves have phase
    720, while a supplied zero amplitude is an interpolation constraint.

    PyGTide and offline polar motion require WGS84 ellipsoidal height
    in metres. Each model defaults to final IERS B. Select rapid or
    predicted data separately for each correction as needed.

    Examples
    --------
    Use three independent corrections with UTC drop clocks, an ellipsoidal
    height of 280 m and a BLQ file containing a single gravity station.

    .. code-block:: console

        $ gabl DATA --tide-model pygtide --polar-model iers \\
              --ellipsoidal-height 280 --ocean-blq site.blq --ocean-admittance full
    """
    parser, args = _parse_args(argv)
    try:
        project = _process(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    with chdir(args.path):
        project.report()
        if args.plot_residuals:
            Path("plot").mkdir(exist_ok=True)
            for name, figure in project.plot_residuals(by=_GROUPS[args.mean_by]):
                figure.savefig(Path("plot") / f"{name}.png")
