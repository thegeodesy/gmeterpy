"""Time and orientation diagnostics for a single GABL occupation."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from thegeodesy import u
from thegeodesy.metrology import Quantity


@dataclass(frozen=True, eq=False)
class SessionEffects:
    """Conditional effects of session time and orientation at one height.

    Attributes
    ----------
    offsets : Quantity
        Downward gravity of each session minus its recorded weighted
        bearing mean, in µGal, in the original session order.
    sessions : pandas.DataFrame
        Detached session table with offsets and standard uncertainties.
    differences : Quantity or None
        Vector in µGal in `table` order, or None without any comparisons.
        All pairs retain their covariance and can be linearly dependent.
    slope : Quantity or None
        One common linear rate across bearings in µGal/h, or None when
        unavailable. A separate intercept is allowed for each bearing.
    trend_status : str
        Whether the slope was estimated or why it is unavailable.
    adjusted : Quantity or None
        Differences minus slope times signed elapsed hours in µGal.
        Repeated-bearing rows are residuals. Opposite-bearing rows
        compare orientations at equal time under the common slope model.
    chi_square, dof : float or None, int or None
        Conditional residual sum of squares after whitening, and the
        number of independent repeat contrasts minus one. Both are
        absent without a trend estimate.
    table : pandas.DataFrame
        Later minus earlier sessions within a bearing, then north minus
        south and east minus west when available. Signed time intervals
        use weighted UTC epochs. `disjoint` flags opposite bearings whose
        session epochs have no overlapping range. Comparing those at a
        common time requires extrapolation. Unavailable standard
        uncertainties and adjustments are NaN.
    """

    offsets: Quantity
    differences: Quantity | None
    slope: Quantity | None
    trend_status: str
    adjusted: Quantity | None
    chi_square: float | None
    dof: int | None
    _sessions: pd.DataFrame = field(repr=False)
    _table: pd.DataFrame = field(repr=False)

    @property
    def sessions(self) -> pd.DataFrame:
        """Return a detached table in offset vector order."""
        return self._sessions.copy()

    @property
    def table(self) -> pd.DataFrame:
        """Return a detached table in difference vector order."""
        return self._table.copy()


def _standard_errors(values):
    return [
        np.nan if (budget := values[i].uncertainty).missing else budget.std.magnitude
        for i in range(values.nominal.size)
    ]


def _trend(delta, hours):
    """Fit one rate after eliminating bearing constants by differencing."""
    if not np.any(hours):
        return None, "no time separation", None
    if delta.uncertainty.missing:
        return None, "unresolved contrast uncertainty", None
    covariance = delta.covariance(delta).magnitude
    if not np.isfinite(covariance).all():
        return None, "nonfinite contrast covariance", None
    scale = np.sqrt(np.diag(covariance))
    if (scale == 0).any():
        return None, "singular contrast covariance", None

    # The first-session differences span all within-bearing contrasts.
    # GLS on this basis is equivalent to eliminating an intercept per bearing.
    correlation = covariance / scale[:, None] / scale
    try:
        if np.linalg.matrix_rank(correlation) < len(hours):
            return None, "singular contrast covariance", None
        root = np.linalg.cholesky(correlation)
        design = np.linalg.solve(root, hours / scale)
        denominator = design @ design
        if not np.isfinite(denominator) or denominator <= 0:
            return None, "unusable trend scale", None
        weights = np.linalg.solve(root.T, design / denominator) / scale
    except np.linalg.LinAlgError:
        return None, "singular contrast covariance", None
    slope = (delta * (weights / u.h)).mean() * len(hours)
    residual = delta.nominal.magnitude - slope.nominal.magnitude * hours
    whitened = np.linalg.solve(root, residual / scale)
    cost = whitened @ whitened
    return slope, "estimated", float(cost)


def session_effects(diagnostics):
    """Compare weighted session and bearing means with the same sources."""
    if diagnostics.reference_height is None:
        raise ValueError(
            "Transfer to a common reporting height before comparing sessions"
        )
    sessions = diagnostics.sessions.table
    bearings = diagnostics.bearings.table
    values = diagnostics.sessions.gravity
    means = diagnostics.bearings.gravity
    bearing_index = {key: i for i, key in enumerate(bearings.id)}
    offsets = values - means[[bearing_index[name] for name in sessions.bearing]]
    sessions["offset_ugal"] = offsets.nominal.magnitude
    sessions["offset_std_ugal"] = _standard_errors(offsets)

    rows, changes, basis = [], [], []
    spans = {}

    def compare(kind, start, end, table, gravity, disjoint=False):
        a, b = table.iloc[start], table.iloc[end]
        elapsed = (b.epoch - a.epoch) / pd.Timedelta(hours=1)
        rows.append((kind, a.id, b.id, elapsed, disjoint))
        changes.append(gravity[end] - gravity[start])

    for name, group in sessions.groupby("bearing", sort=False):
        order = group.sort_values("epoch", kind="stable").index
        spans[name] = (group.epoch.min(), group.epoch.max())
        for i, j in combinations(order, 2):
            if i == order[0]:
                basis.append(len(rows))
            compare("repeat", i, j, sessions, values)

    for start, end in (("s", "n"), ("w", "e")):
        if start in spans and end in spans:
            disjoint = max(spans[start][0], spans[end][0]) > min(
                spans[start][1], spans[end][1]
            )
            compare(
                "opposite",
                bearing_index[start],
                bearing_index[end],
                bearings,
                means,
                disjoint,
            )

    table = pd.DataFrame(
        rows, columns=["kind", "start", "end", "elapsed_h", "disjoint"]
    )
    delta = Quantity.stack(changes) if changes else None
    status = "no repeated bearing"
    slope = cost = dof = adjusted = None
    if basis:
        slope, status, cost = _trend(delta[basis], table.elapsed_h.to_numpy()[basis])
        if slope is not None:
            dof = len(basis) - 1
            adjusted = delta - slope * (table.elapsed_h.to_numpy() * u.h)
    for vector, name in ((delta, "delta"), (adjusted, "adjusted")):
        table[name + "_ugal"] = np.nan if vector is None else vector.nominal.magnitude
        table[name + "_std_ugal"] = (
            np.nan if vector is None else _standard_errors(vector)
        )
    return SessionEffects(
        offsets, delta, slope, status, adjusted, cost, dof, sessions, table
    )
