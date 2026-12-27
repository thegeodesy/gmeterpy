"""Nonnegative Gaussian restricted likelihood for small linear gravity surveys."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.optimize import nnls
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from .variance import VarianceDesign, _readonly


def _check(design):
    if not isinstance(design, VarianceDesign) or design.rank != len(design.labels):
        raise ValueError(
            "Need an identifiable variance design. Inspect rank and ambiguities"
        )


def _contrast_data(design):
    # Remove large meter intercepts before projecting. Scaling protects
    # the rank of the same mean design used to build the contrasts.
    x = design.matrix
    scale = np.linalg.norm(x, axis=0)
    normalized = x / np.where(scale > 0, scale, 1)
    beta = np.linalg.lstsq(normalized, design.values, rcond=None)[0]
    return design.contrasts @ (design.values - normalized @ beta)


def _evaluate(design, z, q, *, derivatives=False):
    s = design.projected_fixed + np.einsum("i,ijk->jk", q, design.projected)
    # A singular limit changes support and cannot compete by dropping rows.
    if not np.isfinite(s).all() or np.any(s.diagonal() <= 0):
        raise ValueError("Candidate loses positive definite contrast support")
    std = np.sqrt(s.diagonal())
    corr = s / std[:, None] / std
    eigen = np.linalg.eigvalsh(corr)
    if eigen[0] <= len(s) * np.finfo(float).eps * eigen[-1]:
        raise ValueError("Candidate loses positive definite contrast support")
    lower = std[:, None] * np.linalg.cholesky(corr)
    v = solve_triangular(lower, z, lower=True)
    objective = float(np.log(lower.diagonal()).sum() + 0.5 * (v @ v))
    if not derivatives:
        return objective
    white = []
    for t in design.projected:
        a = solve_triangular(lower, t, lower=True)
        white.append(solve_triangular(lower, a.T, lower=True))
    # Flatten the whitened shapes for a Gram representation of expected
    # information. W.T @ error is the negative gradient.
    w = np.asarray(white).reshape(len(q), -1).T / np.sqrt(2.0)
    error = (np.outer(v, v) - np.eye(len(v))).ravel() / np.sqrt(2.0)
    return objective, w, error


def reml_objective(design, coefficients):
    """Evaluate the restricted negative log likelihood for a candidate.

    Parameters
    ----------
    design : VarianceDesign
        Identifiable linear model with fixed contrast support.
    coefficients : mapping
        Nonnegative values in the order-independent format accepted by
        ``design.covariance``. Numeric values use ``design.units``.

    Returns
    -------
    float
        Half of log determinant plus quadratic discrepancy, with
        covariance in µGal² and the constant Gaussian term omitted.
        Compare only on the same observations and contrast space.

    Raises
    ------
    ValueError
        If the coefficients or the contrast covariance are invalid.
    """
    _check(design)
    return _evaluate(design, _contrast_data(design), design._vector(coefficients))


def _solve(design, start, limit, held=None):
    z = _contrast_data(design)
    q = start.copy()
    free = (
        np.arange(len(q)) != held if held is not None else np.ones(len(q), dtype=bool)
    )
    if held is not None:
        # A zero on the baseline boundary may supply the directions
        # lost when a different component is held at zero.
        try:
            _evaluate(design, z, q)
        except (ValueError, np.linalg.LinAlgError):
            lift = free & (q == 0)
            q[lift] = 1 / design._scales[lift]
    message = "Iteration limit reached"
    converged = False
    for iteration in range(limit + 1):
        value, w, error = _evaluate(design, z, q, derivatives=True)
        scale = np.linalg.norm(w, axis=0)
        if not np.isfinite(scale).all() or np.any(scale == 0):
            message = "Unresolved local information"
            break
        normalized = w / scale
        gradient = -(normalized.T @ error)
        projected = np.where((q == 0) & (gradient > 0), 0.0, gradient)
        if not free.any() or np.max(abs(projected[free])) <= 1e-7:
            converged = True
            message = "Constrained score converged"
            break
        if iteration == limit:
            break

        # Fisher scoring with nonnegative coefficients. The constrained
        # local quadratic is a least squares problem in scaled coordinates.
        try:
            target = error + w[:, free] @ q[free]
            step = np.zeros_like(q)
            step[free] = nnls(normalized[:, free], target)[0] / scale[free] - q[free]
        except (RuntimeError, np.linalg.LinAlgError):
            message = "Scoring subproblem failed"
            break
        slope = gradient @ (step * scale)
        if slope >= 0:
            message = "No descent direction"
            break
        for half in range(40):
            fraction = 2.0 ** (-half)
            trial = np.maximum(q + fraction * step, 0)
            try:
                candidate = _evaluate(design, z, trial)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if candidate <= value + 1e-4 * fraction * slope + 8 * np.finfo(
                float
            ).eps * max(1, abs(value)):
                q = trial
                break
        else:
            message = "Line search failed on fixed contrast support"
            break
    return q, value, w, iteration, converged, message


@dataclass(frozen=True, slots=True, eq=False)
class REMLFit:
    """Candidate variance estimates with explicit convergence and boundary status.

    Attributes
    ----------
    design : VarianceDesign
        Original observations, design, fixed covariance and component shapes.
    start, estimates : numpy.ndarray
        Initial and final coefficients in label order and design units.
        Unconverged estimates are diagnostic iterates only.
    objective : float
        Restricted negative log likelihood, omitting the Gaussian constant.
    iterations, converged, message : int, bool, str
        Number of scoring updates, success flag and termination reason.
    parameter_covariance : numpy.ndarray or None
        Approximate inverse expected information in products of the
        coefficient units. Unavailable on a boundary, after failure
        or if the information cannot be stably inverted.
    """

    design: VarianceDesign
    start: np.ndarray
    estimates: np.ndarray
    objective: float
    iterations: int
    converged: bool
    message: str
    parameter_covariance: np.ndarray | None

    @property
    def table(self):
        """Component labels, units, initial and fitted values and local standard errors."""
        c = self.parameter_covariance
        return pd.DataFrame(
            dict(
                label=list(self.design.labels),
                unit=list(self.design.units),
                start=self.start.copy(),
                estimate=self.estimates.copy(),
                boundary=self.estimates == 0,
                std=np.sqrt(np.diag(c)) if c is not None else np.nan,
            )
        )

    def covariance(self):
        """Candidate observation covariance in µGal² conditional on a converged fit."""
        if not self.converged:
            raise ValueError("Cannot use an unconverged variance fit")
        return self.design.covariance(
            dict(zip(self.design.labels, self.estimates, strict=True))
        )

    def profile(self, label, grid, *, max_iterations=100):
        """Hold one coefficient fixed and refit the others over a grid.

        Parameters
        ----------
        label : hashable
            A coefficient label from ``design.labels``.
        grid : iterable
            Nonnegative candidate values in the coefficient unit.
        max_iterations : int, optional
            Positive scoring limit per point, default 100.

        Returns
        -------
        pandas.DataFrame
            Fixed coefficient, twice the change in negative log
            likelihood and convergence status. Failed or singular
            points have missing deviance. A negative deviance calls
            for revisiting the initial solution.

        Raises
        ------
        ValueError
            For unsuccessful baseline, invalid label, grid or limit.

        Notes
        -----
        Inspect profile shape at a boundary. No confidence coverage
        is assigned to the grid or to a particular cutoff.
        """
        if not self.converged or label not in self.design.labels:
            raise ValueError("Profile a known coefficient of a converged solution")
        _limit(max_iterations)
        idx = self.design.labels.index(label)
        out = []
        for x in grid:
            q = self.estimates.copy()
            q[idx] = (
                magnitude_in(x, self.design.units[idx])
                if isinstance(x, u.Quantity)
                else x
            )
            if not np.isfinite(q[idx]) or q[idx] < 0:
                raise ValueError("Invalid profile grid")
            try:
                _, value, _, _, ok, status = _solve(self.design, q, max_iterations, idx)
            except (ValueError, np.linalg.LinAlgError):
                value, ok, status = np.nan, False, "Invalid contrast support"
            out.append(
                (q[idx], 2 * (value - self.objective) if ok else np.nan, ok, status)
            )
        return pd.DataFrame(out, columns=["value", "deviance", "converged", "message"])


def _limit(limit):
    if isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 1:
        raise ValueError("Supply a positive integer iteration limit")


def fit_reml(design, *, start=None, max_iterations=100):
    """Estimate nonnegative variance coefficients by restricted likelihood.

    Parameters
    ----------
    design : VarianceDesign
        Fixed linear gravity model with identifiable variance components.
    start : mapping, optional
        One nonnegative coefficient per label, using the units of
        ``design.covariance``. Defaults to one in each coefficient unit.
        Initial contrast covariance must be positive definite.
    max_iterations : int, optional
        Maximum scoring updates, default 100.

    Returns
    -------
    REMLFit
        Candidate solution. Check ``converged`` and the component table
        before use. The original design and all weights remain unchanged.

    Raises
    ------
    ValueError
        For confounded coefficients, invalid starts or iteration limit.

    Notes
    -----
    Assume zero-mean Gaussian errors and a fixed linear design. Minimize
    the restricted negative log likelihood on orthonormal error contrasts
    using constrained Fisher scoring with backtracking. Require a projected
    score below 1e-7 in units of its expected standard deviation. This
    numerical tolerance is separate from the statistical precision.
    Check sensitivity to starting values and profile weak components.
    A stationary solution need not be the global minimum. A boundary
    estimate of zero cannot establish absence of the effect.

    Examples
    --------
    >>> from thegeodesy import u
    >>> import numpy as np
    >>> from gmeterpy.analysis import variance_design
    >>> d = variance_design([1, 3, 5]*u.uGal, np.ones((3,1)), {"reading": np.eye(3)})
    >>> result = fit_reml(d)
    >>> result.converged, round(float(result.estimates[0]), 6)
    (True, 4.0)
    """
    _check(design)
    _limit(max_iterations)
    initial = np.ones(len(design.labels)) if start is None else design._vector(start)
    q, value, w, n, ok, message = _solve(design, initial, max_iterations)
    covariance = None
    if ok and np.all(q > 0):
        scale = np.linalg.norm(w, axis=0)
        _, singular, right = np.linalg.svd(w / scale, full_matrices=False)
        if singular[-1] > np.sqrt(np.finfo(float).eps) * singular[0]:
            covariance = _readonly(
                ((right.T / singular**2) @ right) / scale[:, None] / scale
            )
    return REMLFit(
        design, _readonly(initial), _readonly(q), value, n, ok, message, covariance
    )
