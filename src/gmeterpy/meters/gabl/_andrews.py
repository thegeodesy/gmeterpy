"""Estimate corrected gravity independently in each GABL session."""

from typing import NamedTuple

import numpy as np
import pandas as pd
from thegeodesy import u
from thegeodesy.analysis import andrews_location

from . import _review, processing
from ._provenance import ocean_source


class AndrewsSessions(NamedTuple):
    """Independent session estimates and the drops used to compute them.

    Attributes
    ----------
    summary : pandas.DataFrame
        Indexed by session (seance), with azimuth, total rows, number
        submitted to the fit (used) and number of positive weights (drops).
        Downward gravity (g_result), H1 standard error (stderr) and robust
        residual scale (scale) are in µGal. Iterations count location updates.
    drops : pandas.DataFrame
        One row per original drop, in input order. The session, series and
        drop number (nn) identify each row even at repeated UTC epochs.
        Corrected downward gravity (g_result) is in µGal. A false used flag
        marks a prior exclusion or nonfinite observation. Both such rows and
        observations outside the wave have zero weight. The dimensionless
        fitting weights (weight) are also divided by their session sum
        (normalised_weight). Neither column propagates source uncertainty.
    ocean_loading : dict
        Source of the ocean correction and UTC coverage of the input.
    """

    summary: pd.DataFrame
    drops: pd.DataFrame
    ocean_loading: dict


def _gravity(data, unit):
    """Distinguish missing drops from precision loss during conversion."""
    if "g_result" not in data or data.g_result.dtype.kind not in "iuf":
        raise ValueError("Expected real corrected gravity for every GABL drop")

    values = data.g_result
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        raw = values.to_numpy(dtype=float, na_value=np.nan)
        if values.dtype.kind in "iu" or values.dtype.itemsize > 8:
            present = values.notna()
            original = values[present].to_numpy()
            if not np.array_equal(raw[present].astype(original.dtype), original):
                raise ValueError("Cannot resolve GABL gravity in binary64")

        gravity = u.Quantity(raw, unit).m_as(u.uGal)

    finite = np.isfinite(raw)
    if (
        not np.array_equal(finite, np.isfinite(gravity))
        or np.any((raw != 0) & (gravity == 0))
        or np.unique(raw[finite]).size != np.unique(gravity[finite]).size
    ):
        raise ValueError("Cannot resolve GABL gravity in µGal")
    return gravity


def fit_sessions(project, *, occupation=False):
    """Run the provider once per session, using positions for repeated epochs."""
    if project.height_profile is not None and not occupation:
        raise ValueError("Estimate Andrews sessions before height transfer")
    if project.occupation is not None:
        project._check_occupation_rows()
    if project._reviews and project._needs_filter:
        raise ValueError("Reprocess the revised corrections before applying review")

    data = processing._reviewed_drops(project._reporting_data(), ["nn"])
    gravity = _gravity(data, project.units.get("g_result", u.uGal))

    # Undo automatic screening, preserving initial exclusions and the
    # operator's last explicit choice for each drop.
    eligible = data.accepted | data.get("_sigma_rejected", False)
    used = eligible.to_numpy(dtype=bool, copy=True)
    if project._reviews:
        positions = _review.positions(project._drop_ids())
        _review.initial_flags(data, positions, project._reviews)
        for edit in project._reviews:
            used[positions[edit.key]] = edit.accepted
    if (
        project.height_profile is not None
        and not np.isfinite(data.c_height[used]).all()
    ):
        raise ValueError("Height transfer must cover all eligible Andrews drops")
    used &= np.isfinite(gravity)

    weights = np.zeros(len(data))
    normalised = np.zeros(len(data))
    records = []
    sessions = data.groupby("seance", observed=True, sort=False)
    for session, indices in sessions.indices.items():
        selected = indices[used[indices]]
        try:
            fit = andrews_location(gravity[selected] * u.uGal)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(
                f"Cannot estimate GABL session {session!r}: {exc}"
            ) from exc
        weights[selected] = fit.weights
        normalised[selected] = fit.weights / fit.weights.sum()
        records.append(
            dict(
                seance=session,
                azimuth=data.azimuth.iloc[indices[0]],
                total=len(indices),
                used=len(selected),
                drops=np.count_nonzero(fit.weights),
                g_result=float(fit.location.m_as(u.uGal)),
                stderr=float(fit.standard_error.m_as(u.uGal)),
                scale=float(fit.scale.m_as(u.uGal)),
                iterations=fit.iterations,
            )
        )

    drops = data[["seance", "azimuth", "series", "nn", "time"]].reset_index(drop=True)
    if data.index.tz is not None:
        drops["time"] = data.index.tz_convert("UTC")
    drops = drops.assign(
        g_result=gravity, used=used, weight=weights, normalised_weight=normalised
    )
    source = ocean_source(project)
    source["unit"] = str(u.uGal)
    return AndrewsSessions(pd.DataFrame(records).set_index("seance"), drops, source)
