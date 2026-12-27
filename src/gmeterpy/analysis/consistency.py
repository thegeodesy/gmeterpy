"""A common-gravity hypothesis for compatible absolute occupations."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import chi2
from thegeodesy.metrology import Quantity, propagate

from .differences import OccupationDifferences


@dataclass(frozen=True, eq=False)
class OccupationConsistency:
    """Conditional common-gravity estimate and evidence against equality.

    Attributes
    ----------
    gravity : Quantity
        Best linear unbiased estimate of common downward gravity in µGal
        under the stated covariance model. Common unresolved offsets
        remain in its budget even when the test is fully determined.
    residuals : Quantity
        Observed minus fitted gravity in µGal, in collection order.
        The residuals share sources and are generally correlated.
    contrasts : OccupationDifferences
        A linearly independent basis of n − 1 end minus reference
        differences in µGal. They are generally correlated.
    whitened : tuple of float
        Dimensionless contrasts after triangular whitening in basis
        order. Each element can depend on preceding contrasts.
    chi_square : float
        Sum of squares of the whitened contrasts.
    dof : int
        Number of independent contrasts.
    p_value : float
        Nominal upper-tail probability for fixed Gaussian covariance.
        Estimated variances, selected observations and data-dependent
        weights can affect this interpretation.
    table : pandas.DataFrame
        Visit weights, observations and signed residuals with standard
        uncertainties. Standardized residuals are undefined at zero
        variance. Generalized least squares can give negative weights.

    Notes
    -----
    Use `Occupations.consistency`. A small tail probability can reflect
    a gravity change, incompatible corrections, a systematic error or
    an incomplete covariance model. The test does not identify the cause.
    """

    gravity: Quantity
    residuals: Quantity
    contrasts: OccupationDifferences
    whitened: tuple[float, ...]
    chi_square: float
    dof: int
    p_value: float
    _table: pd.DataFrame = field(repr=False)

    @property
    def table(self) -> pd.DataFrame:
        """Return detached visit diagnostics in the original order."""
        return self._table.copy()


def consistency(visits, reference):
    """Eliminate the unknown level before factoring the contrast covariance."""
    if len(visits) < 2:
        raise ValueError("Need at least two visits to assess common gravity")

    # Prefer a precise reference to avoid inducing a large common component
    # in every contrast. Stable labels make offline load order immaterial.
    if reference is None:
        std = visits.gravity.uncertainty.known_std.magnitude
        reference = min(zip(std, visits, strict=True))[1]
    if not isinstance(reference, str) or reference not in visits:
        raise KeyError(f"Unknown reference visit {reference!r}")
    names = sorted(name for name in visits if name != reference)
    contrasts = visits.differences((reference, name) for name in names)
    delta = contrasts.gravity
    if missing := delta.uncertainty.missing:
        raise ValueError(f"Unresolved contrast uncertainty: {', '.join(missing)}")

    covariance = contrasts.covariance().magnitude
    if not np.isfinite(covariance).all():
        raise ValueError("Nonfinite contrast covariance")
    scale = np.sqrt(np.diag(covariance))
    message = "Common-gravity test requires nonsingular contrast covariance"
    if (scale == 0).any():
        raise ValueError(message)
    correlation = covariance / scale[:, None] / scale
    try:
        if np.linalg.matrix_rank(correlation) != len(names):
            raise ValueError(message)
        root = np.linalg.cholesky(correlation)
    except np.linalg.LinAlgError as exc:
        raise ValueError(message) from exc
    with np.errstate(over="ignore", invalid="ignore"):
        z = np.linalg.solve(root, delta.nominal.magnitude / scale)
        cost = float(z @ z)
    if not np.isfinite(cost):
        raise ValueError("Nonfinite common-gravity statistic")

    # For d = g_other − g_ref, minimize var(g_ref + wᵀd) by solving
    # C_d w = −cov(d, g_ref). Keep differences small throughout.
    cross = delta.covariance(visits.gravity).magnitude
    labels = list(visits)
    fixed = np.flatnonzero(~np.any(cross, axis=0))
    if len(fixed):
        # A visit orthogonal to every contrast already minimizes variance.
        # Preserve its exact zero residual even for a different reference.
        label = labels[fixed[0]]
        fitted = visits[label].gravity
        residuals = visits.gravity - fitted
        by_name = {key: float(key == label) for key in labels}
    else:
        origin = visits[reference].gravity
        rhs = np.linalg.solve(root, -cross[:, labels.index(reference)] / scale)
        weights = np.linalg.solve(root.T, rhs) / scale
        change = propagate(
            (weights @ delta.nominal.magnitude) * delta.nominal.units,
            (delta, sparse.csr_matrix(weights)),
        )
        fitted = origin + change
        residuals = (visits.gravity - origin) - change
        by_name = dict(zip(names, weights, strict=True))
        by_name[reference] = 1 - weights.sum()

    values = residuals.nominal.magnitude
    std = residuals.uncertainty.std.magnitude
    table = pd.DataFrame(
        dict(
            weight=[by_name[name] for name in visits],
            gravity_ugal=visits.gravity.nominal.magnitude,
            residual_ugal=values,
            residual_std_ugal=std,
            standardized=np.divide(
                values, std, where=std > 0, out=np.full_like(values, np.nan)
            ),
        ),
        index=pd.Index(visits, name="visit"),
    )
    dof = len(names)
    return OccupationConsistency(
        fitted,
        residuals,
        contrasts,
        tuple(map(float, z)),
        cost,
        dof,
        float(chi2.sf(cost, dof)),
        table,
    )
