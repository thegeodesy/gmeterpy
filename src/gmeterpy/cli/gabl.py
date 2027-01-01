#!/usr/bin/env python

"""Fit GABL drops and reduce an occupation with independent gravity corrections."""

import argparse
import configparser
import math
import sys
from contextlib import chdir
from pathlib import Path

from thegeodesy import u

from gmeterpy.meters.gabl import process_project
from gmeterpy.meters.gabl._provenance import write_source
from gmeterpy.meters.gabl.workflow import CHOICES, GROUPS


def _config_defaults(path):
    config = configparser.ConfigParser()
    with path.open() as stream:
        config.read_file(stream)

    defaults = {}
    for option, value in config.items("ProjectParams"):
        key = option.replace("-", "_")
        if key in ("plot_residuals", "andrews_sessions", "andrews_occupation"):
            value = config.getboolean("ProjectParams", option)
        elif key in ("tide", "ocean_blq"):
            value = path.parent / value
        defaults[key] = value

    if "timedelta" in defaults:
        defaults.setdefault("timezone", defaults.pop("timedelta"))
    return defaults


def _baro_factor(text):
    """Keep the coefficient and its unit together across INI overrides."""
    for suffix, pressure in (("uGal/hPa", u.hPa), ("uGal/mmHg", u.mmHg)):
        if text.endswith(suffix):
            return float(text.removesuffix(suffix)) * u.uGal / pressure
    return float(text)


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
  gabl DATA --tide tide.dat --prolet-ocean embedded --andrews-occupation
  gabl DATA --tide tide.dat --prolet-ocean separate
  gabl DATA --tide tide.dat --prolet-ocean separate --ocean-blq site.blq
  gabl DATA --tide tide.dat --prolet-ocean replay
  gabl DATA --tide-model pygtide --polar-model iers --ellipsoidal-height 280
  gabl DATA --tide-model pygtide --ellipsoidal-height 280 --ocean-blq site.blq

Check how PROLET BODY was predicted. Historical replay can count loading twice.
PyGTide and geocentric polar motion require the WGS84 ellipsoidal height.
BLQ gravity uses the sensor height above the water reference.
Use otl to prepare a gravity BLQ file from a local ocean tide model.
Standard reports include ocean_loading.json with the active correction source.
Andrews occupation reports use the prefix andrews_occupation_.
Choose only one Andrews mode and leave sigma and grouping at their defaults.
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
        help="height above the WGS84 ellipsoid in metres for PyGTide or geocentric polar motion",
    )
    station.add_argument(
        "--timezone",
        type=float,
        default=0.0,
        help="instrument time minus UTC in hours (default 0)",
    )
    station.add_argument(
        "--baro-factor",
        type=_baro_factor,
        default=0.3,
        help="signed barometric admittance, e.g. 0.3uGal/hPa or 0.4uGal/mmHg "
        "(bare numbers in µGal/mmHg, default 0.3). For negative values use "
        "--baro-factor=-0.3uGal/hPa",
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
        choices=CHOICES["tide_model"],
        default="prolet",
        help="solid Earth tide source (default prolet)",
    )
    models.add_argument(
        "--prolet-ocean",
        choices=CHOICES["prolet_ocean"],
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
        choices=CHOICES["ocean_admittance"],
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
        choices=CHOICES["polar_model"],
        default="legacy",
        help="historical station geometry (default) or geocentric geometry "
        "with ellipsoidal height. Both use installed IERS poles",
    )
    models.add_argument(
        "--tide-iers",
        choices=CHOICES["tide_iers"],
        help="UT1 data permitted for PyGTide (default final)",
    )
    models.add_argument(
        "--ocean-iers",
        choices=CHOICES["ocean_iers"],
        help="UT1 data permitted for --ocean-blq (default final)",
    )
    models.add_argument(
        "--polar-iers",
        choices=CHOICES["polar_iers"],
        help="pole data permitted for either geometry (default final)",
    )

    processing = parser.add_argument_group("processing")
    processing.add_argument(
        "--tdb",
        type=int,
        default=0,
        help="discard initial samples and start elapsed time at the first retained crossing",
    )
    processing.add_argument(
        "--tda",
        type=int,
        default=0,
        help="discard final samples, keeping at least four samples per drop after both trims",
    )
    processing.add_argument(
        "--sigma", type=float, default=3.0, help="rejection level (default 3)"
    )
    processing.add_argument(
        "--reject-by",
        type=str.lower,
        choices=CHOICES["reject_by"],
        default="series",
        help="group drops for screening (default series)",
    )
    processing.add_argument(
        "--mean-by",
        type=str.lower,
        choices=CHOICES["mean_by"],
        default="series",
        help="group drops for averaging (default series)",
    )
    processing.add_argument(
        "--drop-model",
        choices=CHOICES["drop_model"],
        default="OLS",
        help="regression model for fitting drops (default OLS)",
    )
    processing.add_argument(
        "--light-sampling",
        choices=CHOICES["light_sampling"],
        help="light-time correction for equal distances (esd, OLS default) "
        "or equal times (est, historical replay and RLM default)",
    )
    processing.add_argument(
        "--andrews-sessions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="fit Andrews' wave per session instead of clipping and combining drops",
    )
    processing.add_argument(
        "--andrews-occupation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="combine Andrews session estimates from complete opposing pairs",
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
    if args.andrews_sessions and args.andrews_occupation:
        parser.error("choose either --andrews-sessions or --andrews-occupation")
    if (args.andrews_sessions or args.andrews_occupation) and args.plot_residuals:
        parser.error("Andrews estimates cannot be combined with --plot-residuals")
    if not math.isfinite(args.sigma) or args.sigma <= 0:
        parser.error("--sigma must be finite and positive")

    # argparse type-converts string defaults but skips its choices check.
    for key, choices in CHOICES.items():
        value = getattr(args, key)
        if value is not None and value not in choices:
            parser.error(f"invalid {key} in ProjectParams: {value!r}")

    if args.ocean_blq is not None and args.ocean_admittance is None:
        args.ocean_admittance = "auto"


def _process(args):
    """Pass the resolved command-line settings to the Python procedure."""
    return process_project(
        args.path,
        station=args.station,
        station_id=args.station_id,
        lat=args.lat,
        lon=args.lon,
        elev=args.elev,
        ellipsoidal_height=args.ellipsoidal_height,
        timezone=args.timezone,
        baro_factor=args.baro_factor,
        tide=args.tide,
        tide_model=args.tide_model,
        prolet_ocean=args.prolet_ocean,
        ocean_blq=args.ocean_blq,
        ocean_admittance=args.ocean_admittance,
        ocean_station=args.ocean_station,
        ocean_height=args.ocean_height,
        ocean_recorded_elevation=args.ocean_recorded_elevation,
        polar_model=args.polar_model,
        tide_iers=args.tide_iers,
        ocean_iers=args.ocean_iers,
        polar_iers=args.polar_iers,
        tdb=args.tdb,
        tda=args.tda,
        sigma=args.sigma,
        reject_by=args.reject_by,
        mean_by=args.mean_by,
        andrews_sessions=args.andrews_sessions,
        andrews_occupation=args.andrews_occupation,
        drop_model=args.drop_model,
        light_sampling=args.light_sampling,
        progress=True,
        notify=lambda message: print(message, file=sys.stderr),
    )


def main(argv=None):
    """Reduce a GABL occupation or individual sessions in the data directory.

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
        With ``--andrews-sessions``, write only ``andrews_sessions.csv``,
        ``andrews_drops.csv`` and ``andrews_ocean_loading.json``. The
        session report gives downward gravity and H1 sampling error in
        µGal. The drop table gives UTC times and dimensionless weights.
        This mode bypasses sigma clipping and occupation averaging.

        With ``--andrews-occupation``, write five CSV tables for sessions,
        drops, azimuths, directions and the final estimate. Their filenames
        and ``ocean_loading.json`` have the prefix ``andrews_occupation_``.
        The final table reports downward gravity, H1 sampling error and
        known physical standard uncertainty in µGal. Missing uncertainty
        sources are listed separately. The error measures may overlap.
        Both Andrews modes require default grouping and sigma settings and
        no plots. Choose only one mode.

        Otherwise write the standard GABL reports and any requested
        residual plots. Occupation reports use UTC and express gravity and
        corrections in µGal. They include ``ocean_loading.json`` with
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

    PyGTide and geocentric polar motion require WGS84 ellipsoidal height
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
        if args.andrews_sessions:
            tables = ["andrews_sessions.csv", "andrews_drops.csv"]
            project.summary.to_csv(tables[0])
            project.drops.to_csv(tables[1], index=False)
            write_source(project.ocean_loading, tables, "andrews_ocean_loading.json")
            return

        if args.andrews_occupation:
            tables = {
                "andrews_occupation_sessions.csv": project.summary,
                "andrews_occupation_drops.csv": project.drops,
                "andrews_occupation_azimuths.csv": project.azimuths,
                "andrews_occupation_directions.csv": project.directions,
                "andrews_occupation_final.csv": project.final,
            }
            for name, table in tables.items():
                table.to_csv(name, index=table.index.name is not None)
            write_source(
                project.ocean_loading, tables, "andrews_occupation_ocean_loading.json"
            )
            return

        project.report()
        if args.plot_residuals:
            Path("plot").mkdir(exist_ok=True)
            for name, figure in project.plot_residuals(by=GROUPS[args.mean_by]):
                figure.savefig(Path("plot") / f"{name}.png")
