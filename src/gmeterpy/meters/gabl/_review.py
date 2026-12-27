"""Operator decisions applied after GABL screening, keyed by original drop ID."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Decision:
    key: tuple
    accepted: bool
    reason: str


def decisions(reject, reinstate, reason):
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Give a nonempty reason for the drop review")

    changes = []
    for keys, accept in ((reject, False), (reinstate, True)):
        if isinstance(keys, tuple) and len(keys) == 3 and isinstance(keys[0], str):
            keys = (keys,)
        for key in keys:
            if (
                not isinstance(key, tuple)
                or len(key) != 3
                or not pd.api.types.is_hashable(key)
            ):
                raise ValueError("Expected a (seance, series, nn) drop ID")
            changes.append(Decision(key, accept, reason.strip()))

    if not changes or len({item.key for item in changes}) != len(changes):
        raise ValueError("Specify at least one change and each drop ID only once")
    return tuple(changes)


def positions(ids):
    index = {key: i for i, key in enumerate(ids)}
    if None in index or len(index) != len(ids):
        raise ValueError("Expected unique, complete GABL drop IDs")
    return index


def apply(data, index, changes):
    """Validate the whole sequence before publishing any new flags."""
    flags = data.accepted.to_numpy(dtype=bool, copy=True)
    gravity = data.g_result.to_numpy(dtype=float, na_value=np.nan)
    for edit in changes:
        if edit.key not in index:
            raise ValueError(f"Unknown GABL drop ID {edit.key}")
        i = index[edit.key]
        if flags[i] == edit.accepted:
            raise ValueError(
                f"Review would leave the decision unchanged for {edit.key}"
            )
        if edit.accepted and not np.isfinite(gravity[i]):
            raise ValueError(f"Cannot reinstate nonfinite gravity for {edit.key}")
        flags[i] = edit.accepted

    data["accepted"] = flags


def initial_flags(data, index, changes):
    """Undo only the operator decisions to recover the pre-review selection."""
    flags = data.accepted.to_numpy(dtype=bool, copy=True)
    for edit in reversed(changes):
        i = index[edit.key]
        if flags[i] != edit.accepted:
            raise ValueError(f"Acceptance changed outside review for {edit.key}")
        flags[i] = not edit.accepted
    return flags


def review_table(project):
    rows = project.drop_contributions
    if rows is None:
        raise RuntimeError("Process the GABL occupation before reviewing drops")
    data = project.data
    index = positions(rows.id)
    initial = initial_flags(data, index, project._reviews)
    automatic = data.get("_sigma_rejected", False)
    finite = np.isfinite(data.g_result.to_numpy(dtype=float, na_value=np.nan))
    category = np.where(initial, "accepted", "prior exclusion")
    category = np.where(automatic, np.where(finite, "sigma", "nonfinite"), category)
    reasons = {edit.key: edit.reason for edit in project._reviews}

    review = rows[["id", "time", "accepted", "weight"]].copy()
    review["initial_accepted"] = initial
    review["initial_reason"] = category
    review["reason"] = np.where(
        initial == rows.accepted,
        category,
        np.where(rows.accepted, "reinstated", "rejected"),
    )
    review["explanation"] = [reasons.get(key, "") for key in rows.id]
    return review
