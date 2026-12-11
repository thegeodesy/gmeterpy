"""Argument definitions for vgfit."""

import argparse
import shlex
from functools import partial
from pathlib import Path
from typing import ClassVar

from .config import (
    CONFIG_KEYS,
    FORMATS,
    LAYOUTS,
    REPORTS,
    STYLES,
    load_config,
    normalize_columns,
    normalize_setting,
)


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
        "quality",
        "style",
        "leave_one_set_out",
        "check",
        "config",
        "show_config",
        "save_config",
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
  %(prog)s ties.csv --config vgfit.toml --report brief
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
        "--config", type=Path, metavar="FILE", help="Read defaults from a TOML file"
    )
    files.add_argument(
        "file",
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
        "--save-config",
        type=Path,
        metavar="FILE",
        help="Export reusable TOML settings without fitting",
    )
    modes.add_argument(
        "--show-config",
        action="store_true",
        help="Show effective settings and their sources",
    )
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
        "--unweighted",
        action="store_true",
        help="Ignore configured level uncertainty columns",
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
    reporting.add_argument(
        "--quality", action="store_true", help="Assess fit and requested diagnostics"
    )
    reporting.add_argument(
        "--report-layout",
        choices=LAYOUTS,
        default="classic",
        help="Text layout (default: classic)",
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
        "--style",
        choices=STYLES,
        default="standard",
        help="Plot appearance (default: standard)",
    )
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

    overrides = parser.add_argument_group("Configuration overrides")
    for flag, dest, help_text in [
        ("--no-quality", "quality", "Hide the quality assessment"),
        ("--no-symmetric-x", "symmetric_x", "Disable symmetric gravity limits"),
        ("--no-legend", "show_legend", "Hide the plot legend"),
        ("--fixed-limits", "auto_limits", "Disable automatic plot limits"),
        ("--no-loso", "leave_one_set_out", "Skip leave-one-set-out diagnostics"),
        ("--no-sets", "sets", "Hide the measurement-set table"),
    ]:
        overrides.add_argument(
            flag,
            dest=dest,
            action="store_false",
            default=argparse.SUPPRESS,
            help=help_text,
        )
    overrides.add_argument(
        "--no-compare",
        dest="compare",
        action="store_const",
        const=None,
        default=argparse.SUPPRESS,
        help="Skip model comparison",
    )
    return parser


def parse_options(
    parser: argparse.ArgumentParser, argv: list[str]
) -> tuple[argparse.Namespace, dict[str, str]]:
    # Seed configurable fields with a distinct sentinel. argparse then sets
    # only supplied options, including negative flags and explicit defaults.
    missing = object()
    keys = (*CONFIG_KEYS, "output_dir", "name", "overwrite", "file")
    namespace = argparse.Namespace(**dict.fromkeys(keys, missing))
    args = parser.parse_args(argv, namespace=namespace)
    defaults = {}
    if args.config is not None:
        try:
            defaults = load_config(args.config)
        except (OSError, ValueError, OverflowError) as error:
            parser.error(f"{args.config}: {error}")
    origins = {key: "command line" for key in vars(args)}
    for key in keys:
        if getattr(args, key) is not missing:
            continue
        if key in defaults:
            setattr(args, key, defaults[key])
            origins[key] = args.config.name
        else:
            default = parser.get_default(key)
            setattr(args, key, None if default is argparse.SUPPRESS else default)
            origins[key] = "default"
    for key in (
        "exclude_set",
        "transfer",
        "highlight_set",
        "gradient",
        "mean_gradient",
    ):
        if not getattr(args, key):
            origins[key] = "default"
    if args.compare == []:
        args.compare = [1, 2, 3]
    if args.output is not None:
        choices = [name.strip() for name in args.output.split(",")]
        if set(choices) - {"plot", "report", "json", "residuals", "terminal"}:
            parser.error("--output accepts plot, report, json, residuals or terminal")
        args.output = ",".join(dict.fromkeys(choices))
    if args.level_covariance or args.unweighted:
        args.weights = None
        origins["weights"] = "command line"
    if (args.output or args.residuals) and (
        args.check or args.show_config or args.save_config or args.summary_only
    ):
        parser.error(
            "--output and --residuals require a normal fit. Use --output terminal for a file-free fit"
        )
    if args.save_config and args.json:
        parser.error("--save-config and --json cannot be combined")
    try:
        if args.columns:
            args.columns = normalize_columns(args.columns)
        for key in ("delimiter", "comment", "encoding"):
            if getattr(args, key) is not None:
                setattr(args, key, normalize_setting(key, getattr(args, key)))
    except ValueError as error:
        parser.error(str(error))
    return args, origins


def replay_command(args: argparse.Namespace) -> str:
    """Replay the analysis locally without original paths or overwrite permission."""
    filename = Path(args.file).name
    if filename.startswith("-") and filename != "-":
        filename = "./" + filename
    tokens = ["vgfit", filename]
    for key, value in sorted(vars(args).items()):
        if (
            key
            in {
                "file",
                "config",
                "save_config",
                "output_dir",
                "overwrite",
                "quiet",
                "unweighted",
                "verbose",
            }
            or value is None
        ):
            continue
        if (key, value) in (
            ("style", "standard"),
            ("report_layout", "classic"),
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
