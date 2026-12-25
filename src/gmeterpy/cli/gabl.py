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
from gmeterpy.corrections.tides.prolet import prolet
from gmeterpy.meters.gabl import corrections
from gmeterpy.meters.gabl.core import GABLProject

_GROUPS = {
    "series": ["azimuth", "seance", "series"],
    "seance": ["azimuth", "seance"],
    "azimuth": ["azimuth"],
}
_IERS = ("final", "rapid", "predicted")
_CHOICES = {
    "tide_model": ("prolet", "pygtide"),
    "polar_model": ("legacy", "iers"),
    "tide_iers": _IERS,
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
        elif key == "tide":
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
  gabl DATA --tide tide.dat
  gabl DATA --tide tide.dat --polar-model iers --ellipsoidal-height 280
  gabl DATA --tide-model pygtide --polar-model iers --ellipsoidal-height 280

PyGTide and offline polar motion require the WGS84 ellipsoidal height.
Each uses final IERS B by default. Rapid permits observed IERS A values.
Predicted also permits forecasts.""",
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
        help="UTC PROLET file supplying BODY and Ocean by default. "
        "PyGTide uses only the Ocean column and omits ocean loading without a file.",
    )
    models.add_argument(
        "--tide-model",
        choices=_CHOICES["tide_model"],
        default="prolet",
        help="solid Earth tide source (default prolet)",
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


def _file_term(project, path, component):
    samples = prolet(path, which=component)
    if (
        samples.index.min() > project.index.min()
        or samples.index.max() < project.index.max()
    ):
        raise ValueError(f"PROLET {component} samples must cover all UTC drop times")
    return samples


def _process(args):
    meta = {
        "station": args.station,
        "sid": args.station_id,
        "baro_factor": args.baro_factor,
    }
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
        project.set_correction("c_tide", _file_term(project, args.tide, "solid"))

    if args.tide is not None:
        project.set_correction("c_ocean", _file_term(project, args.tide, "ocean"))
    else:
        print(
            "Ocean loading omitted. Supply --tide FILE for the PROLET Ocean column.",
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

    for name in ("c_tide", "c_polar"):
        metadata = project.quantity(name).info.meta
        if metadata and "earth_orientation" in metadata:
            status = metadata["earth_orientation"]["status"]
            print(f"{name} uses {status} IERS data.", file=sys.stderr)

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
        precedence. A relative PROLET path in the INI file is resolved
        beside that file.

    Returns
    -------
    None
        Writes the standard GABL reports and any requested residual plots.
        Reports use UTC and express gravity and corrections in µGal.

    Raises
    ------
    SystemExit
        With status 2 for invalid arguments or an unavailable correction.
        Help exits with status 0.

    Notes
    -----
    By default, use the PROLET BODY and Ocean columns and the historical
    automatic pole lookup. Selecting PyGTide replaces only BODY. Without
    a file, PyGTide runs without ocean loading. The offline IERS pole
    model is selected independently. Both new models require a WGS84
    ellipsoidal height in metres and use final IERS B by default.

    Examples
    --------
    Run both models with a station height of 280 m and UTC drop clocks.

    .. code-block:: console

        $ gabl DATA --tide-model pygtide --polar-model iers --ellipsoidal-height 280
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
