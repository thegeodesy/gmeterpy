"""Argument definitions for vgfit."""

import argparse
import shlex
from functools import partial
from pathlib import Path
from typing import ClassVar

FORMATS = ("png", "pdf", "svg")
REPORTS = ("brief", "standard", "full")


class CompactHelp(argparse.RawDescriptionHelpFormatter):
    """Show common actions from the same parser used for extended help."""

    common: ClassVar[set[str]] = {
        "help",
        "help_all",
        "file",
        "station",
        "degree",
        "exclude_set",
        "reference_height",
        "output_dir",
        "output",
        "residuals",
        "weights",
        "summary_only",
        "gradient",
        "transfer",
        "compare",
        "sets",
        "leave_one_set_out",
        "check",
        "json",
    }

    def add_argument(self, action):
        if action.dest in self.common and not any(
            flag.startswith("--no-") for flag in action.option_strings
        ):
            super().add_argument(action)


def build_parser(*, extended: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        usage="%(prog)s FILE [OPTIONS]",
        description="Fit a vertical gravity model from gravity differences.",
        epilog="""Examples:
  %(prog)s ties.csv
  %(prog)s ties.csv --compare --loso -s
  %(prog)s ties.csv --transfer 0.710 0"""
        if not extended
        else """Examples:
  %(prog)s ties.csv --compare --loso -s
  %(prog)s ties.csv --report brief
  %(prog)s ties.csv --gradient 0 0.71 1 --sets --summary-only
  %(prog)s ties.csv --check
  %(prog)s ties.csv --summary-only --transfer 0.710 0
  %(prog)s ties.csv -d 1 --leave-one-set-out
  %(prog)s ties.csv -x 2004/4 -o reviewed
  %(prog)s ties.csv -c 1 4 5 6 --height-unit m""",
        formatter_class=partial(
            argparse.RawDescriptionHelpFormatter if extended else CompactHelp,
            max_help_position=31,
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
        help="Tie CSV (set_id, h1, h2, delta_g). Use '-' for stdin.",
        metavar="FILE",
    )
    files.add_argument(
        "-n",
        "--station",
        help="Station label and stdin filename prefix",
        metavar="STATION",
    )
    files.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Output directory, created if needed (default: .)",
    )
    files.add_argument(
        "--output",
        metavar="LIST",
        help="Comma-separated plot, report, json, residuals, terminal",
    )
    files.add_argument(
        "--residuals",
        action="store_true",
        help="Also save a four-panel level residual plot",
    )
    files.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output files",
    )

    files.add_argument(
        "--name", metavar="NAME", help="Output basename without file extension"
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
        "--hu",
        metavar="UNIT",
        help="Override detected height unit (fallback: mm)",
    )
    csv_format.add_argument(
        "--gravity-unit",
        "--gu",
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
        help="Degree of the polynomial model (default: 2).",
        metavar="DEGREE",
    )
    fitting.add_argument(
        "-x",
        "--exclude",
        "--exclude-set",
        dest="exclude_set",
        action="append",
        default=[],
        metavar="ID",
        help="Exclude a set by ID or campaign/set. Repeat for multiple sets",
    )

    reporting = parser.add_argument_group("Diagnostics and reporting")
    reporting.add_argument(
        "--transfer",
        type=float,
        nargs=2,
        action="append",
        metavar=("FROM", "TO"),
        help="Predict gravity change between heights in metres (repeatable)",
    )
    reporting.add_argument(
        "--leave-one-set-out",
        "--loso",
        action="store_true",
        help="Check transfer shifts to 0 m per omitted set",
    )
    detail = reporting.add_mutually_exclusive_group()
    detail.add_argument(
        "--report",
        choices=REPORTS,
        default="full",
        help="Text report detail (default: full)",
    )
    detail.add_argument(
        "--no-full-fit",
        dest="report",
        action="store_const",
        const="standard",
        help="Alias for --report standard",
    )

    reporting.add_argument(
        "--json", action="store_true", help="Write one JSON result to stdout"
    )
    fitting.add_argument(
        "--compare",
        type=int,
        nargs="*",
        metavar="N",
        help="Compare degrees (default: 1 2 3 when requested)",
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
        "--symmetric-x",
        action="store_true",
        help="Autoscale gravity symmetrically about zero unless --xlim is set",
    )
    plotting.add_argument(
        "--format",
        choices=FORMATS,
        default="png",
        help="Plot file type (default: png)",
    )
    plotting.add_argument(
        "--auto-limits",
        "--auto",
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
        "--show-legend",
        dest="show_legend",
        action="store_true",
        help="Show set IDs in the plot legend",
    )
    plotting.add_argument(
        "--highlight",
        "--highlight-set",
        dest="highlight_set",
        action="append",
        metavar="ID",
        help="Highlight a set (repeatable)",
    )
    plotting.add_argument(
        "-r",
        "--reference-height",
        "--ref",
        dest="reference_height",
        type=float,
        default=0.710,
        metavar="METRES",
        help="Uncertainty band reference (default: 0.710 m)",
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
        if args.name is not None:
            args.station, args.name = args.name, None
    if args.file is None:
        parser.error("the following arguments are required: FILE")
    if args.compare == []:
        args.compare = [1, 2, 3]
    if args.output is not None:
        choices = [name.strip() for name in args.output.split(",")]
        if set(choices) - {"plot", "report", "json", "residuals", "terminal"}:
            parser.error("--output accepts plot, report, json, residuals or terminal")
        args.output = ",".join(dict.fromkeys(choices))
    if (args.output or args.residuals) and (args.check or args.summary_only):
        parser.error(
            "--output and --residuals require a normal fit. Use --output terminal for a file-free fit"
        )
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
        elif key in {"exclude_set", "highlight_set", "transfer", "mean_gradient"}:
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
