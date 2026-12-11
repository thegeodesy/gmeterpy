"""Input diagnostics for the file-free validation mode."""

import numpy as np
import pandas as pd

from gmeterpy.models.vgg import PreparedTies


def check_cells(data, columns):
    """Collect all invalid cells before attempting a fit."""
    errors = []
    for key, name in columns.items():
        values = data[name]
        if key == "set_id":
            invalid = values.isna() | values.astype(str).str.strip().eq("")
        else:
            invalid = ~np.isfinite(pd.to_numeric(values, errors="coerce"))
        for index in np.flatnonzero(invalid):
            errors.append(
                f"Column {name!r}, data row {index + 1}: invalid {key} ({values.iloc[index]!r})"
            )
    if "campaign_id" in data:
        bad = data.campaign_id.isna() | data.campaign_id.astype(str).str.strip().eq("")
        for index in np.flatnonzero(bad):
            errors.append(f"Missing campaign_id in data row {index + 1}")
    if errors:
        raise ValueError("\n".join(errors))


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
