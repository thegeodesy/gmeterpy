"""Argument definitions for vgfit."""

import argparse
import shlex
from functools import partial
from math import isfinite
from pathlib import Path
from typing import ClassVar

FORMATS = ("png", "pdf", "svg")
REPORTS = ("standard", "full")


class CompactHelp(argparse.RawDescriptionHelpFormatter):
    """Show common actions from the same parser used for extended help."""

    common: ClassVar[set[str]] = {
        "help",
        "help_all",
        "file",
        "station",
        "degree",
        "exclude",
        "reference_height",
        "output_dir",
        "residuals",
        "overwrite",
        "summary_only",
        "transfer",
        "compare",
        "leave_one_set_out",
        "check",
    }

    def add_argument(self, action):
        if action.dest in self.common:
            super().add_argument(action)


def build_parser(*, extended: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        usage="%(prog)s FILE [OPTIONS]",
        description="Fit a vertical gravity model from CSV ties (set_id, h1, h2, delta_g).",
        epilog="""Examples:
  %(prog)s ties.csv
  %(prog)s ties.csv --compare --loso -s
  %(prog)s ties.csv --transfer 0.710 0"""
        if not extended
        else """Examples:
  %(prog)s ties.csv --compare --loso -s
  %(prog)s -i ties.csv -n Aboa
  %(prog)s ties.csv --report standard
  %(prog)s ties.csv --gradient 0 0.71 1 --sets --summary-only
  %(prog)s ties.csv --check
  %(prog)s ties.csv --summary-only --transfer 0.710 0
  %(prog)s ties.csv -d 1 --leave-one-set-out
  %(prog)s ties.csv -x 2004/4 -o reviewed
  %(prog)s ties.csv -c 1 4 5 6 --height-unit m""",
        formatter_class=partial(
            argparse.RawDescriptionHelpFormatter if extended else CompactHelp,
            max_help_position=34,
        ),
    )
    parser.add_argument(
        "--help-all",
        action="help",
        dest="help_all",
        help="Show all options and examples",
    )
    files = parser.add_argument_group("Input and output")
    files.add_argument(
        "-i",
        "--input",
        metavar="FILE",
        help="Legacy input. --name sets the station. Replaces STATION_all.png and vg_STATION_fit_all.txt",
    )
    files.add_argument(
        "file",
        nargs="?",
        help="Tie CSV or '-' for stdin",
        metavar="FILE",
    )
    files.add_argument(
        "-n",
        "--station",
        "--name",
        help="Station label and stdin filename prefix",
        metavar="STATION",
    )
    files.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Output directory (default: current directory)",
    )
    files.add_argument(
        "--residuals",
        action="store_true",
        help="Also save a four-panel residual plot",
    )
    files.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output files",
    )

    modes = files.add_mutually_exclusive_group()
    modes.add_argument(
        "--check",
        action="store_true",
        help="Validate input and fit without writing files",
    )
    modes.add_argument(
        "-s",
        "--summary-only",
        action="store_true",
        help="Show results without writing files",
    )
    verbosity = files.add_mutually_exclusive_group()
    verbosity.add_argument(
        "-q", "--quiet", action="store_true", help="Suppress success output"
    )
    verbosity.add_argument(
        "-v", "--verbose", action="store_true", help="Show input columns and units"
    )

    csv_format = parser.add_argument_group("CSV format")
    csv_format.add_argument(
        "--delimiter", default=",", help="Field separator, e.g. ';' or tab"
    )
    csv_format.add_argument(
        "--decimal", choices=(".", ","), default=".", help="Decimal separator"
    )
    csv_format.add_argument(
        "--encoding", default="utf-8", help="Input encoding (default: utf-8)"
    )
    csv_format.add_argument(
        "--comment", metavar="CHAR", help="Ignore records starting with this character"
    )
    csv_format.add_argument(
        "-c",
        "--columns",
        nargs=4,
        metavar=("SET", "H1", "H2", "DG"),
        help="Four column names or 1-based numbers",
    )
    csv_format.add_argument(
        "--height-unit",
        metavar="UNIT",
        help="Override detected height unit (fallback: mm)",
    )
    csv_format.add_argument(
        "--gravity-unit",
        metavar="UNIT",
        help="Override detected gravity unit (fallback: uGal)",
    )

    fitting = parser.add_argument_group("Fitting")
    weighting = fitting.add_mutually_exclusive_group()
    weighting.add_argument(
        "--weights",
        nargs=2,
        metavar=("SD1", "SD2"),
        help="Columns of known level standard uncertainties in input gravity units",
    )
    weighting.add_argument(
        "--level-covariance",
        type=Path,
        metavar="FILE",
        help="JSON covariance matrices for reconstructed levels by set",
    )
    fitting.add_argument(
        "-d",
        "--degree",
        type=int,
        default=2,
        help="Polynomial degree (default: 2)",
        metavar="DEGREE",
    )
    fitting.add_argument(
        "-x",
        "--exclude",
        action="append",
        default=[],
        metavar="ID",
        help="Exclude ID or campaign/set (repeatable)",
    )

    reporting = parser.add_argument_group("Diagnostics and reporting")
    reporting.add_argument(
        "--transfer",
        type=float,
        nargs=2,
        action="append",
        metavar=("FROM", "TO"),
        help="Transfer between heights in m (repeatable)",
    )
    reporting.add_argument(
        "--leave-one-set-out",
        "--loso",
        action="store_true",
        help="Check transfer shifts to 0 m per omitted set",
    )
    reporting.add_argument(
        "--report",
        choices=REPORTS,
        default="full",
        help="Text report detail (default: full)",
    )
    reporting.add_argument(
        "--json", action="store_true", help="Write one JSON result to stdout"
    )
    fitting.add_argument(
        "--compare",
        type=int,
        nargs="*",
        metavar="N",
        help="Compare degrees (default: 1 2 3)",
    )
    reporting.add_argument(
        "--gradient",
        nargs="+",
        type=float,
        action="extend",
        default=[],
        metavar="M",
        help="Local gradients at heights in metres",
    )
    reporting.add_argument(
        "--mean-gradient",
        nargs=2,
        type=float,
        action="append",
        default=[],
        metavar=("FROM", "TO"),
        help="Interval gradient in metres (repeatable)",
    )
    reporting.add_argument(
        "--sets", action="store_true", help="Summarize retained measurement sets"
    )
    plotting = parser.add_argument_group("Plotting")
    plotting.add_argument(
        "--format",
        choices=FORMATS,
        default="png",
        help="Plot file type (default: png)",
    )
    plotting.add_argument(
        "--auto-limits",
        action="store_true",
        help="Scale axes to observations and fit",
    )
    for axis, unit in [("x", "uGal"), ("y", "m")]:
        plotting.add_argument(
            f"--{axis}lim",
            nargs=2,
            type=float,
            metavar=("MIN", "MAX"),
            help=f"Override {axis} limits in {unit}",
        )
    plotting.add_argument(
        "--legend",
        action="store_true",
        help="Show set IDs in the plot legend",
    )
    plotting.add_argument(
        "-r",
        "--reference-height",
        type=float,
        default=0.710,
        metavar="METRES",
        help="Reference for uncertainty (default: 0.710 m)",
    )

    return parser


def parse_options(
    parser: argparse.ArgumentParser, argv: list[str]
) -> argparse.Namespace:
    args = parser.parse_args(argv)
    if args.input is not None:
        if args.file is not None:
            parser.error("Use either FILE or --input, not both")
        args.file = args.input
    if args.file is None:
        parser.error("the following arguments are required: FILE")
    if args.compare == []:
        args.compare = [1, 2, 3]
    if args.residuals and (args.check or args.summary_only):
        parser.error("--residuals requires a fit that writes files")
    if args.columns:
        values = [value.strip() for value in args.columns]
        if not all(values):
            parser.error("Invalid column name or number")
        try:
            args.columns = list(map(int, values))
        except ValueError:
            if any(value.lstrip("+-").isdigit() for value in values):
                parser.error(
                    "invalid int value in column mapping. Use four names or four numbers"
                )
            args.columns = values
    if args.delimiter in ("tab", r"\t"):
        args.delimiter = "\t"
    for key in ("delimiter", "comment"):
        value = getattr(args, key)
        if value is not None and (
            len(value) != 1 or not value.isascii() or value in '\r\n\0"'
        ):
            parser.error(f"Invalid value for {key!r}: {value!r}")
    if args.delimiter == args.decimal:
        parser.error("--delimiter and --decimal must differ")
    if args.comment == args.delimiter:
        parser.error("--comment and --delimiter must differ")
    if not all(map(isfinite, args.gradient)):
        parser.error("--gradient requires finite heights in metres")
    if any(not (isfinite(a) and isfinite(b)) or a == b for a, b in args.mean_gradient):
        parser.error("--mean-gradient requires two distinct finite heights in metres")
    if args.check and (args.gradient or args.mean_gradient):
        parser.error("--check cannot be combined with gradient predictions")
    if args.json and args.quiet:
        parser.error("--json and --quiet cannot be combined")
    if args.compare and (args.check or min(args.compare) < 1):
        parser.error(
            "--compare requires positive degrees and cannot be used with --check"
        )
    for axis in ("xlim", "ylim"):
        limits = getattr(args, axis)
        if limits and (not all(map(isfinite, limits)) or limits[0] >= limits[1]):
            parser.error(f"--{axis} requires two increasing finite limits")
    if not isfinite(args.reference_height):
        parser.error("--reference-height must be finite")
    if args.check and (args.transfer or args.leave_one_set_out):
        parser.error(
            "--check cannot be combined with --transfer or --leave-one-set-out"
        )
    if args.transfer and any(
        not (isfinite(a) and isfinite(b)) or a == b for a, b in args.transfer
    ):
        parser.error("--transfer requires two distinct finite heights in metres")
    return args


def replay_command(args: argparse.Namespace) -> str:
    """Replay the analysis locally without original paths or overwrite permission."""
    filename = Path(args.file).name
    if filename.startswith("-") and filename != "-":
        filename = "./" + filename
    # Replay with positional syntax so legacy runs cannot silently replace files.
    tokens = ["vgfit", filename]
    for key, value in sorted(vars(args).items()):
        if (
            key
            in {
                "file",
                "input",
                "output_dir",
                "overwrite",
                "quiet",
                "verbose",
            }
            or value is None
        ):
            continue
        if (key, value) in (
            ("delimiter", ","),
            ("decimal", "."),
            ("encoding", "utf-8"),
        ):
            continue
        if key == "level_covariance":
            value = value.name
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                tokens.append(flag)
        elif key in {"exclude", "transfer", "mean_gradient"}:
            for item in value:
                if isinstance(item, list):
                    tokens.extend([flag, *map(str, item)])
                else:
                    tokens.append(f"{flag}={item}")
        elif isinstance(value, list):
            if value:
                tokens.extend([flag, *map(str, value)])
        else:
            tokens.append(f"{flag}={value}")
    return shlex.join(tokens)
