"""Column mapping and validation for vgfit tie tables."""

import csv
import hashlib
import sys
from collections.abc import Mapping
from io import StringIO
from itertools import chain
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

LEGACY_COLUMNS = {
    "set_id": "runn",
    "h1": "level_1",
    "h2": "level_2",
    "delta_g": "delta_g",
}


def resolve_columns(
    data: pd.DataFrame, overrides: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Use explicit mappings first, followed by Python names and legacy names."""
    overrides = overrides or {}
    return {
        field: overrides.get(field, field if field in data.columns else legacy)
        for field, legacy in LEGACY_COLUMNS.items()
    }


def numeric_column(data: pd.DataFrame, header: str) -> NDArray[np.float64]:
    """Read finite numbers and identify the first invalid cell by source row."""
    column = cast(pd.Series, data[header])
    values = np.asarray(pd.to_numeric(column, errors="coerce"), dtype=float)
    invalid = np.flatnonzero(~np.isfinite(values))
    if invalid.size:
        row = int(invalid[0])
        value = column.iloc[row]
        found = "a missing value" if pd.isna(value) else repr(value)
        raise ValueError(
            f"Column {header!r} requires a finite number in data row {row + 1}. Found {found}."
        )
    return values


def detect_columns(data: pd.DataFrame) -> dict[str, str]:
    """Keep established header precedence, then try descriptive aliases."""
    columns = resolve_columns(data)
    for field, name in columns.items():
        if name in data.columns:
            continue
        matches = [
            header
            for header in data.columns
            if header in HEADER_UNITS.get(field, {}) or header in ALIASES[field]
        ]
        if len(matches) != 1:
            problem = (
                f"Ambiguous columns for {field}: {', '.join(matches)}"
                if matches
                else (f"Missing CSV column for {field}. Expected {field} or {name}")
            )
            raise ValueError(
                f"{problem}. Found: {', '.join(data.columns)}. "
                "Use -c SET H1 H2 DG with names or 1-based column numbers."
            )
        columns[field] = matches[0]
    return columns


ALIASES = {
    "set_id": ("set", "run_id"),
    "h1": ("lower_height", "reference_height", "from_height"),
    "h2": ("upper_height", "target_height", "to_height"),
    "delta_g": ("gravity_difference", "dg"),
}
HEADER_UNITS = {
    key: {
        f"{name}_{unit}": unit
        for name in (key, *ALIASES[key])
        for unit in ("mm", "cm", "m")
    }
    for key in ("h1", "h2")
}
HEADER_UNITS["delta_g"] = {
    f"{name}_{unit.lower()}": unit
    for name in ("delta_g", *ALIASES["delta_g"])
    for unit in ("uGal", "mGal")
}


def source_units(
    columns: Mapping[str, str], height: str | None, gravity: str | None
) -> tuple[str, str]:
    """Infer units only from recognized headers, unless explicitly overridden."""
    if height is None:
        height_units = HEADER_UNITS["h1"] | HEADER_UNITS["h2"]
        units = {height_units.get(columns[key], "mm") for key in ("h1", "h2")}
        if len(units) != 1:
            raise ValueError(
                "Height units differ. Convert both heights to the same unit or specify --height-unit if both use one unit."
            )
        height = units.pop()
    if gravity is None:
        gravity = HEADER_UNITS["delta_g"].get(columns["delta_g"], "uGal")
    return height, gravity


def column_mapping(data, requested):
    """Resolve all four fields together, keeping positional mappings compatible."""
    if requested is None:
        return detect_columns(data)
    if all(isinstance(item, int) for item in requested):
        if any(i < 1 or i > len(data.columns) for i in requested):
            raise ValueError(
                f"Column numbers must be between 1 and {len(data.columns)}"
            )
        requested = [data.columns[i - 1] for i in requested]
    for header in requested:
        if header not in data.columns:
            raise ValueError(
                f"Missing CSV column {header!r}. Found: {', '.join(data.columns)}"
            )
    if len(set(requested)) != 4:
        raise ValueError("Each fit field must map to a different CSV column")
    return dict(zip(LEGACY_COLUMNS, requested, strict=True))


def _records(stream, comment):
    """Skip comment lines only at record boundaries, preserving quoted text."""
    for index, line in enumerate(stream):
        if index == 0:
            line = line.removeprefix("\ufeff")
        if line.strip() and not (comment and line.lstrip().startswith(comment)):
            yield line


def _headers(stream, args):
    first = next(_records(stream, args.comment), None)
    if first is None:
        raise ValueError("No columns to parse from file")
    reader = csv.reader(
        chain([first], stream), delimiter=args.delimiter, skipinitialspace=True
    )
    names = [name.strip() or f"Unnamed: {i}" for i, name in enumerate(next(reader))]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate CSV headers after trimming whitespace")
    return names


def read_input(path, args):
    """Read just the header for configuration, or hash and parse the same bytes."""
    delimiter = args.delimiter
    if delimiter == args.decimal:
        raise ValueError("--delimiter and --decimal must differ")
    if args.comment == delimiter:
        raise ValueError("--comment and --delimiter must differ")
    if args.show_config or args.save_config:
        if path is not None:
            with path.open(encoding=args.encoding, newline="") as stream:
                names = _headers(stream, args)
        else:
            import codecs

            binary = getattr(sys.stdin, "buffer", None)
            reader = (
                codecs.getreader(args.encoding)(binary)
                if binary is not None
                else sys.stdin
            )
            names = _headers(reader, args)
        return pd.DataFrame(columns=names), None

    raw = (
        path.read_bytes()
        if path is not None
        else getattr(sys.stdin, "buffer", sys.stdin).read()
    )
    if isinstance(raw, str):
        raw = raw.encode(args.encoding)
    stream = StringIO(raw.decode(args.encoding), newline="")
    names = _headers(stream, args)
    if args.comment:
        body = StringIO(newline="")
        writer = csv.writer(body, delimiter=delimiter)
        for line in _records(stream, args.comment):
            # Consume continuation lines from the original stream, including
            # any beginning with the configured comment character.
            writer.writerow(
                next(
                    csv.reader(chain([line], stream), delimiter=delimiter, strict=True)
                )
            )
        body.seek(0)
    else:
        body = stream
    data = pd.read_csv(
        body,
        sep=delimiter,
        decimal=args.decimal,
        names=names,
        dtype={"campaign_id": str, "tie_id": str},
    )
    if not isinstance(data.index, pd.RangeIndex):
        raise ValueError(
            "More CSV fields than headers. Check --delimiter and --decimal."
        )
    return data, hashlib.sha256(raw).hexdigest()
