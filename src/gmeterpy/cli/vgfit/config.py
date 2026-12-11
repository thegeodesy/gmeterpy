"""Read explicitly selected vgfit defaults without granting overwrite permission."""

import codecs
import json
import tomllib
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from .input import HEADER_UNITS

STYLES = ("standard", "publication", "monochrome")
LAYOUTS = ("classic", "readable")
FORMATS = ("png", "pdf", "svg")
REPORTS = ("brief", "standard", "full")


CHOICES = {
    "style": STYLES,
    "report_layout": LAYOUTS,
    "format": FORMATS,
    "report": REPORTS,
    "decimal": (".", ","),
}
SWITCHES = (
    "show_legend",
    "auto_limits",
    "leave_one_set_out",
    "sets",
    "quality",
    "symmetric_x",
)
TEXT = ("height_unit", "gravity_unit", "station", "encoding")
CONFIG_KEYS = (
    *TEXT,
    "degree",
    "reference_height",
    "columns",
    "weights",
    "delimiter",
    "comment",
    "compare",
    "xlim",
    "ylim",
    *SWITCHES,
    *CHOICES,
)


def normalize_columns(values):
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError("Expected four column names or numbers")
    normalized = []
    for value in values:
        if isinstance(value, str):
            value = value.strip()
            try:
                value = int(value)
            except ValueError:
                pass
        if type(value) not in (int, str) or value == "":
            raise ValueError("Invalid column name or number")
        normalized.append(value)
    if len({type(value) for value in normalized}) != 1:
        raise ValueError(
            "invalid int value in column mapping. Use four names or four numbers"
        )
    return normalized


def normalize_setting(key, value):
    if key in TEXT:
        valid = isinstance(value, str) and bool(value.strip())
        if valid and key == "encoding":
            try:
                codecs.lookup(value)
            except LookupError as error:
                raise ValueError(str(error)) from error
    elif key == "degree":
        valid = type(value) is int and value > 0
    elif key == "reference_height":
        valid = type(value) in (float, int) and isfinite(value)
    elif key in SWITCHES:
        valid = isinstance(value, bool)
    elif key in CHOICES:
        valid = value in CHOICES[key]
    elif key in {"delimiter", "comment"}:
        if key == "delimiter" and value in ("tab", r"\t"):
            value = "\t"
        valid = (
            isinstance(value, str)
            and len(value) == 1
            and value.isascii()
            and value not in ("\r", "\n", "\0", '"')
        )
    elif key == "weights":
        valid = (
            isinstance(value, list)
            and len(value) == 2
            and all(isinstance(x, str) and x.strip() for x in value)
        )
    elif key == "columns":
        value = normalize_columns(value)
        valid = len(set(value)) == 4 and all(isinstance(x, str) or x > 0 for x in value)
    elif key == "compare":
        valid = (
            isinstance(value, list)
            and bool(value)
            and all(type(x) is int and x > 0 for x in value)
        )
    elif key in {"xlim", "ylim"}:
        valid = (
            isinstance(value, list)
            and len(value) == 2
            and all(type(x) in (float, int) and isfinite(x) for x in value)
            and value[0] < value[1]
        )
    else:
        raise ValueError(f"Unknown configuration key {key!r}")
    if not valid:
        raise ValueError(f"Invalid value for {key!r}: {value!r}")
    return value


def load_config(path: Path) -> dict:
    with path.open("rb") as stream:
        values = tomllib.load(stream)
    return {key: normalize_setting(key, value) for key, value in values.items()}


def save_config(args, columns, height, gravity):
    """Export portable defaults with resolved names and no dataset selections."""
    path = args.save_config
    for source in (args.file, args.config, args.level_covariance):
        if (
            source is not None
            and source != "-"
            and Path(source).resolve() == path.resolve()
        ):
            raise ValueError("Configuration output points to an input file")
    if args.level_covariance:
        raise ValueError(
            "Dataset-specific covariance matrices cannot be saved as reusable defaults. Omit --level-covariance when exporting."
        )
    values = {
        key: getattr(args, key) for key in CONFIG_KEYS if getattr(args, key) is not None
    }
    values.update(
        columns=list(columns.values()), height_unit=height, gravity_unit=gravity
    )
    # A numeric header is indistinguishable from a positional CLI argument.
    if args.columns and all(isinstance(x, int) for x in args.columns):
        try:
            if normalize_columns(values["columns"]) != values["columns"]:
                values["columns"] = args.columns
        except ValueError:
            values["columns"] = args.columns
    if not args.station:
        values.pop("station", None)
    # Supported TOML values are strings, finite numbers, booleans and flat arrays.
    text = "".join(
        f"{key} = {json.dumps(value, ensure_ascii=False, allow_nan=False)}\n"
        for key, value in values.items()
    )
    if tomllib.loads(text) != values:
        raise ValueError("Configuration cannot be represented as TOML")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Refusing to replace a configuration symlink")
    try:
        with TemporaryDirectory(dir=path.parent, prefix=".vgfit-") as directory:
            staged = Path(directory) / "settings.toml"
            staged.write_text(text, encoding="utf-8")
            if args.overwrite:
                staged.replace(path)
            else:
                path.hardlink_to(staged)
    except FileExistsError as error:
        raise ValueError(
            f"{path} already exists. Use --overwrite to replace it."
        ) from error
    if not args.quiet:
        print(f"Wrote configuration to {path}")


def show_config(args, origins, columns, height, gravity):
    """Display resolved input and analysis settings without running a fit."""

    if args.quiet:
        return
    settings = {}
    for key, value in sorted(vars(args).items()):
        if key in {
            "config",
            "show_config",
            "save_config",
            "json",
            "quiet",
            "verbose",
            "check",
            "summary_only",
        }:
            continue
        source = origins[key]
        if key == "columns":
            if value is None:
                source = "CSV header"
            value = columns
        elif key in {"height_unit", "gravity_unit"}:
            fields = ("h1", "h2") if key == "height_unit" else ("delta_g",)
            if value is None and any(
                columns[k] in HEADER_UNITS[field] for k in fields for field in fields
            ):
                source = "CSV header"
            value = height if key == "height_unit" else gravity
        elif key == "xlim" and value is None and args.symmetric_x:
            value = "symmetric automatic"
            source = origins["symmetric_x"]
        elif key in {"xlim", "ylim"} and value is None:
            value = (
                "automatic"
                if args.auto_limits
                else [-10, 10]
                if key == "xlim"
                else [0, 1.4]
            )
            if args.auto_limits:
                source = origins["auto_limits"]
        if isinstance(value, Path):
            value = str(value)
        settings[key] = {"value": value, "source": source}
    if args.json:
        print(json.dumps(settings, indent=2, allow_nan=False))
        return
    print(f"{'Setting':<21} {'Source':<18} Value")
    for key, entry in settings.items():
        value = entry["value"]
        if isinstance(value, dict):
            value = ", ".join(f"{k}={v}" for k, v in value.items())
        if value is None or value == []:
            value = "--"
        print(f"{key:<21} {entry['source']:<18} {value}")
