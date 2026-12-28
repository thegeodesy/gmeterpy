"""Descriptive review of the original Scintrex installations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from thegeodesy.metrology import Quantity

from ._linear import transform
from .loop_differences import _standard_errors


@dataclass(frozen=True, slots=True, eq=False)
class NetworkDiagnostics:
    """Review accepted observations without losing excluded readings.

    Attributes
    ----------
    readings, setups, traverses, meters : pandas.DataFrame
        Reading records and descriptive summaries. A setup number is
        local to one traverse. Gaps in seconds are between consecutive
        recorded or accepted UTC epochs within that installation.
        Summaries use accepted observations and unweighted arithmetic
        means, sample standard deviations (divisor n - 1) and RMS
        observed minus fitted residuals in µGal. Empty groups have
        missing statistics. Singletons have no scatter estimate.
    setup_residuals : Quantity
        Mean residuals in µGal for nonempty setups in table order.
        Use ``setup_residuals.covariance(setup_residuals)`` to include
        dependencies from both input sources and the fitted parameters.
    repeatability : pandas.DataFrame
        Scatter of nonempty setup mean residuals by meter, configuration
        and point. Different field conditions and a fitted drift affect
        this descriptive indicator of repeatability.
    ties : pandas.DataFrame
        Observed reduced differences with their own residuals, excluded
        from all reading summaries.
    """

    readings: pd.DataFrame
    setups: pd.DataFrame
    traverses: pd.DataFrame
    meters: pd.DataFrame
    setup_residuals: Quantity
    repeatability: pd.DataFrame
    ties: pd.DataFrame


def _inventory(problem):
    """Identify raw observations by physical installation in acquisition order."""
    frames = []
    for item in problem.traverses:
        t = item.traverse
        raw = item.table.sort_values("number")
        frames.append(
            raw.assign(
                meter=[t.meter] * len(raw),
                traverse=[t.key] * len(raw),
                configuration=item.calibration.configuration,
                installation=[(*t.key, k) for k in raw.setup],
            )
        )
    if not frames:
        raise ValueError("Diagnostics require individual readings")
    rows = pd.concat(frames, ignore_index=True)
    by_setup = rows.groupby("installation", sort=False)
    rows["gap_s"] = by_setup.utc.diff().dt.total_seconds()
    use = rows.loc[rows.accepted]
    rows["accepted_gap_s"] = (
        use.groupby("installation", sort=False).utc.diff().dt.total_seconds()
    )
    return rows


def _summary(rows, keys):
    groups = rows.groupby(keys, sort=False)
    result = groups.agg(
        recorded=("id", "size"),
        accepted=("accepted", "sum"),
        installations=("installation", "nunique"),
        start=("utc", "first"),
        end=("utc", "last"),
        max_gap_s=("gap_s", "max"),
        max_accepted_gap_s=("accepted_gap_s", "max"),
        mean_residual_ugal=("residual_ugal", "mean"),
        residual_scatter_ugal=("residual_ugal", "std"),
        rms_ugal=("residual_ugal", lambda r: np.sqrt((r**2).mean())),
    )
    result["excluded"] = result.recorded - result.accepted
    return result.reset_index()


def _diagnostics(fit):
    rows = _inventory(fit.problem)
    table = fit.table
    n = int(rows.accepted.sum())
    fitted = table.iloc[:n].set_index("id")
    fields = ("residual_ugal", "residual_std_ugal", "leverage", "fitted_ugal")
    if fit.huber is not None:
        fields += ("huber_group", "huber_cutoff", "huber_radius", "huber_weight")
    for name in fields:
        rows[name] = rows.id.map(fitted[name])

    setups = _summary(
        rows, ["meter", "configuration", "traverse", "setup", "point", "installation"]
    )
    active = setups.accepted > 0
    order = pd.Index(setups.installation[active], tupleize_cols=False)
    index = order.get_indexer(rows.loc[rows.accepted, "installation"])
    weights = np.zeros((len(order), len(table)))
    weights[index, np.arange(n)] = 1 / setups.accepted[active].to_numpy()[index]
    means = transform(weights, fit.residuals)
    setups.loc[active, "mean_residual_std_ugal"] = _standard_errors(means)

    repeatability = (
        setups.loc[active]
        .groupby(["meter", "configuration", "point"], sort=False)
        .agg(
            installations=("setup", "size"), scatter_ugal=("mean_residual_ugal", "std")
        )
        .reset_index()
    )
    return NetworkDiagnostics(
        rows,
        setups,
        _summary(rows, ["meter", "configuration", "traverse"]),
        _summary(rows, ["meter"]),
        means,
        repeatability,
        table.iloc[n:].copy(),
    )
