"""Conditional GABL scatter estimates from contrasts within physical groups."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

import gmeterpy.units as u

if TYPE_CHECKING:
    from .diagnostics import GABLDiagnostics


def _moments(gravity):
    """Sample variance and its expectation from existing signed responses."""
    # Referencing the first observation removes even an unresolved common
    # offset exactly. Centering the differences gives the same scatter.
    delta = gravity - gravity[0]
    if missing := delta.uncertainty.missing:
        raise ValueError(f"Unresolved contrast uncertainty: {', '.join(missing)}")

    values = delta.nominal.to_value(u.uGal)
    n = len(values)
    observed = np.var(values, ddof=1)
    modeled = 0.0
    for matrix in delta._effects.values():
        # tr(C) - sum(C)/n, with C = S S^T. Avoid forming a dense n by n matrix.
        sums = np.asarray(matrix.sum(axis=0)).ravel()
        modeled += matrix.multiply(matrix).sum() - sums @ sums / n

    if not np.isfinite([observed, modeled]).all():
        raise ValueError("Nonfinite repeatability variance")
    return observed, modeled / (n - 1)


@dataclass(frozen=True, eq=False)
class DropRepeatability:
    """Within-series scatter in excess of the existing drop uncertainties.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per contributing physical series, in diagnostic order.
        Variances in µGal² are observed, modeled, signed excess and proposed
        independent additional variance per drop (`added_ugal2`).
        `mean_ugal2` is the latter's contribution to the series mean.
        Counts and dimensionless occupation weights refer to accepted drops.
    pooled : pandas.Series
        Signed moments across the occupation, weighted by degrees of freedom.
    occupation_variance : astropy.units.Quantity
        Additional variance of the occupation mean in µGal² under the
        independent drop scenario, conditional on the original weights.

    Notes
    -----
    Each series has its own nonnegative proposed component. The signed
    excess is retained even when negative. These diagnostics do not
    change the reduction or identify errors common to an entire series.
    """

    _diagnostics: GABLDiagnostics = field(repr=False)
    _table: pd.DataFrame = field(repr=False)

    @property
    def table(self) -> pd.DataFrame:
        """Return a detached table of within-series estimates."""
        return self._table.copy()

    @property
    def pooled(self) -> pd.Series:
        """Return pooled signed moments and the total contrast count."""
        rows = self._table
        cols = ["observed_ugal2", "modeled_ugal2", "excess_ugal2"]
        return pd.Series(
            dict(
                dof=rows.dof.sum(),
                **{col: np.average(rows[col], weights=rows.dof) for col in cols},
            )
        )

    @property
    def occupation_variance(self) -> u.Quantity:
        """Return the projected independent drop contribution in µGal²."""
        rows = self._table
        return (rows.weight**2 @ rows.mean_ugal2) * u.uGal**2


def drop_repeatability(diagnostics):
    """Estimate independent excess drop variance for each physical series."""
    drops = diagnostics.drops
    index = {key: i for i, key in enumerate(drops._rows.id)}
    weights = drops._rows.weight.to_numpy()
    records = []
    for row in diagnostics.series._rows.itertuples():
        positions = [index[key] for key in row.drop_ids]
        if len(positions) < 2:
            raise ValueError(f"Need two accepted drops in series {row.id!r}")
        observed, modeled = _moments(drops.gravity[positions])
        excess = observed - modeled
        added = max(excess, 0.0)
        normalized = weights[positions] / row.weight
        records.append(
            dict(
                id=row.id,
                accepted=row.accepted,
                dof=row.accepted - 1,
                weight=row.weight,
                observed_ugal2=observed,
                modeled_ugal2=modeled,
                excess_ugal2=excess,
                added_ugal2=added,
                mean_ugal2=added * (normalized @ normalized),
            )
        )
    return DropRepeatability(diagnostics, pd.DataFrame(records))
