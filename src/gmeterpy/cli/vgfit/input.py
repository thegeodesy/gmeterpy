"""Read, validate and inspect tie tables and level uncertainties."""

import csv
import hashlib
import json
import sys
from collections.abc import Mapping
from io import StringIO
from itertools import chain

import numpy as np
import pandas as pd
from numpy.typing import NDArray

import gmeterpy.units as u
from gmeterpy.models.vgg import PreparedTies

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


def validate_cells(
    data, columns, *, collect_errors=False
) -> dict[str, NDArray[np.float64]]:
    """Convert measurements once, reporting either the first or all invalid cells."""
    errors = []
    numbers = {}

    def invalid(message):
        if not collect_errors:
            raise ValueError(message)
        errors.append(message)

    for key in ("h1", "h2", "delta_g"):
        header = columns[key]
        column = data[header]
        values = np.asarray(pd.to_numeric(column, errors="coerce"), dtype=float)
        for row in np.flatnonzero(~np.isfinite(values)):
            value = column.iloc[row]
            found = "a missing value" if pd.isna(value) else repr(value)
            invalid(
                f"Column {header!r} requires a finite number in data row {row + 1}. Found {found}."
            )
        numbers[key] = values
    for header, label in [
        (columns["set_id"], "set ID"),
        ("campaign_id", "campaign_id"),
    ]:
        if header in data:
            values = data[header]
            for row in np.flatnonzero(
                values.isna() | values.astype(str).str.strip().eq("")
            ):
                invalid(
                    f"Column {header!r} is missing a {label} in data row {row + 1}."
                )
    if errors:
        raise ValueError("\n".join(errors))
    return numbers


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
    """Hash and parse the same input bytes."""
    delimiter = args.delimiter
    if delimiter == args.decimal:
        raise ValueError("--delimiter and --decimal must differ")
    if args.comment == delimiter:
        raise ValueError("--comment and --delimiter must differ")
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


def inspect_ties(prepared: PreparedTies, degree: int):
    ties = prepared.ties
    duplicates, reversed_rows = [], []
    independent = prepared.independent_differences
    for _, group in ties.groupby("set_id", sort=False):
        seen = set()
        for row in group.itertuples():
            pair = (row.h1, row.h2)
            if pair in seen:
                duplicates.append(row.Index + 1)
            elif pair[::-1] in seen:
                reversed_rows.append(row.Index + 1)
            seen.add(pair)
    if independent <= degree:
        raise ValueError(
            f"Degree {degree} needs more than {degree} independent differences for residual uncertainty. Found {independent}. Use a lower degree or supply more independent measurements."
        )
    return {
        "input_rows": prepared.input_rows,
        "retained_rows": len(ties),
        "distinct_heights": len(set(ties.h1) | set(ties.h2)),
        "independent_differences": independent,
        "redundant_ties": len(ties) - independent,
        "duplicate_rows": duplicates,
        "reversed_rows": reversed_rows,
    }


def _endpoint_variances(prepared, data, columns, unit):
    errors = {}
    for endpoint, header in zip(("h1", "h2"), columns, strict=True):
        if header not in data:
            raise ValueError(f"Missing level uncertainty column {header!r}")
        ties = prepared.ties
        values = pd.to_numeric(data.loc[ties.index, header], errors="coerce")
        for index, key, height, sigma in zip(
            ties.index, ties.set_id, ties[endpoint], values, strict=True
        ):
            if not np.isfinite(sigma) or sigma <= 0:
                raise ValueError(
                    f"Column {header!r} requires a positive level uncertainty in data row {index + 1}"
                )
            old = errors.setdefault((key, height), sigma)
            if old != sigma:
                raise ValueError(
                    f"Conflicting uncertainties for set {key} at {height:g} m in data row {index + 1}"
                )
    sd = np.array(
        [errors[(row.set_id, row.h)] for row in prepared.observations.itertuples()]
    )
    return (sd * unit) ** 2


def _blocks(prepared, raw):
    document = json.loads(raw)
    if not isinstance(document, dict):
        raise ValueError("Expected a JSON object keyed by set ID")
    levels = prepared.observations
    keys = set(map(str, levels.set_id)) | set(map(str, prepared.excluded_set_ids))
    if unknown := document.keys() - keys:
        raise ValueError(f"Unknown covariance sets: {', '.join(sorted(unknown))}")
    covariance = np.zeros((len(levels), len(levels)))
    for key, group in levels.groupby("set_id", sort=False):
        block = document.get(str(key))
        if not isinstance(block, dict) or set(block) != {
            "heights_m",
            "covariance_ugal2",
        }:
            raise ValueError(f"Set {key} requires heights_m and covariance_ugal2")
        try:
            heights = np.asarray(block["heights_m"], dtype=float)
            matrix = np.asarray(block["covariance_ugal2"], dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid covariance block for set {key}") from error
        n = len(group)
        if heights.shape != (n,) or matrix.shape != (n, n):
            raise ValueError(
                f"Expected {n} heights and a {n} by {n} covariance for set {key}"
            )
        matches = np.isclose(
            group.h.to_numpy()[:, None], heights[None, :], rtol=1e-13, atol=0
        )
        if not (np.all(matches.sum(axis=0) == 1) and np.all(matches.sum(axis=1) == 1)):
            raise ValueError(
                f"Covariance heights must match each level once in set {key}"
            )
        order = matches.argmax(axis=1)
        covariance[np.ix_(group.index, group.index)] = matrix[np.ix_(order, order)]
    return covariance * u.uGal**2


def apply_weights(prepared, args, data, unit):
    if args.weights:
        covariance = _endpoint_variances(prepared, data, args.weights, unit)
        metadata = {"type": "independent_levels", "columns": args.weights}
    elif args.level_covariance:
        raw = args.level_covariance.read_bytes()
        covariance = _blocks(prepared, raw)
        metadata = {
            "type": "level_covariance",
            "file": args.level_covariance.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    else:
        return prepared, None
    return prepared.with_covariance(covariance), metadata
