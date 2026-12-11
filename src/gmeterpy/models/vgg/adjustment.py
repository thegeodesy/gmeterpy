"""Conditioned least squares for floating offsets and known level covariance."""

from math import comb

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import (
    GLS,
    OLS,
    WLS,
    OLSResults,
    RegressionResults,
    RegressionResultsWrapper,
)


class NoResidualDegreesOfFreedom(ValueError):
    """The design is full rank but leaves no residual degrees of freedom."""


class _StablePrediction:
    """Evaluate fitted levels and residuals before the physical basis change."""

    @property
    def fittedvalues(self):
        return np.asarray(self.scaled.fittedvalues)

    @property
    def resid(self):
        return np.asarray(self.scaled.resid)

    @property
    def wresid(self):
        return np.asarray(self.scaled.wresid)


class _PhysicalOLS(_StablePrediction, OLSResults):
    pass


class _PhysicalGLS(_StablePrediction, RegressionResults):
    pass


def _back_transform(degree, offsets, center, radius):
    """Map powers of (h-center)/radius to powers of h and floating offsets."""
    transform = np.eye(offsets + degree)
    for j in range(1, degree + 1):
        col = offsets + j - 1
        transform[:offsets, col] = (-center / radius) ** j
        for k in range(1, j + 1):
            transform[offsets + k - 1, col] = (
                comb(j, k) * (-center / radius) ** (j - k) / radius**k
            )
    return transform


def solve_levels(observations, degree, covariance, **kwargs):
    """Return physical statsmodels results and diagnostics of the solved system."""
    h = observations.h.to_numpy()
    y = observations.g.to_numpy(copy=True)
    offsets = pd.get_dummies(observations.set_id, dtype=float)
    n_offsets = len(offsets.columns)
    center = float(h.min() / 2 + h.max() / 2)
    radius = float(np.max(np.abs(h - center)))
    if radius == 0 or degree > len(h) - n_offsets:
        raise ValueError("rank deficient")
    # Avoid returning irrecoverable coefficients when the physical origin
    # is too far outside a very narrow measurement interval.
    if degree * np.log(max(1.0, abs(center) / radius)) >= -np.log(np.finfo(float).eps):
        raise ValueError("physical coefficient transformation loses precision")

    names = [f"offset[run={key}]" for key in offsets.columns] + [
        f"a{i}" for i in range(1, degree + 1)
    ]

    def design(t):
        powers = np.polynomial.polynomial.polyvander(t, degree)[:, 1:]
        return pd.DataFrame(np.column_stack((offsets, powers)), columns=names)

    def backend(x):
        if covariance is None:
            return OLS(y, x, **kwargs)
        if covariance.ndim == 1:
            return WLS(y, x, weights=1 / covariance, **kwargs)
        return GLS(y, x, sigma=covariance, **kwargs)

    scaled = backend(design((h - center) / radius))
    if np.linalg.matrix_rank(scaled.wexog) != len(names):
        raise ValueError("rank deficient")
    if len(h) <= len(names):
        raise NoResidualDegreesOfFreedom
    solution = scaled.fit()
    physical = backend(design(h))
    transform = _back_transform(degree, n_offsets, center, radius)
    # The constant produced by translating the polynomial is absorbed
    # into every offset. Preserve all cross-covariances in this change.
    physical.rank = scaled.rank
    physical.pinv_wexog = transform @ scaled.pinv_wexog
    normalized = physical.pinv_wexog @ physical.pinv_wexog.T
    physical.normalized_cov_params = normalized
    params = transform @ np.asarray(solution.params)
    if not np.isfinite(params).all() or not np.isfinite(normalized).all():
        raise ValueError("non-finite physical coefficients or covariance")
    result_class = _PhysicalOLS if covariance is None else _PhysicalGLS
    options = (
        {}
        if covariance is None
        else dict(cov_type="fixed scale", cov_kwds={"scale": 1.0}, use_t=False)
    )
    result = result_class(physical, params, normalized_cov_params=normalized, **options)
    result.scaled = solution
    return RegressionResultsWrapper(result), n_offsets, float(solution.condition_number)
