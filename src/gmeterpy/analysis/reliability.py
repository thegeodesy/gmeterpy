"""Observation-space bias tests and influence on a directed gravity difference."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.linalg import null_space, solve_triangular
from scipy.optimize import brentq
from scipy.stats import chi2, norm
from thegeodesy import u

from .network import RelativeNetworkFit


def _noncentrality(alpha, power):
    critical = norm.isf(alpha / 2)
    if not np.isfinite(critical):
        raise ValueError("Significance is below floating-point resolution")

    def difference(mu):
        return norm.sf(critical - mu) + norm.sf(critical + mu) - power

    return brentq(difference, 0.0, critical + 12)


@dataclass(frozen=True, slots=True, eq=False)
class NetworkBias:
    """Response to a common additive error in specified observations.

    Attributes
    ----------
    ids : tuple of str
        Affected active identifiers, including directed ties if requested.
    offset, tie_change, residual_change : pint.Quantity
        Injected shift, shift of the requested end-minus-start difference
        and changes of all observed minus fitted residuals in µGal.
    observable : bool
        Whether the direction leaves any residual signature.
    redundancy : float
        Fraction of weighted squared bias remaining in the residuals.
    detectable : pint.Quantity or None
        Magnitude of a common offset in µGal detectable by a single
        prespecified two-sided Gaussian test at the requested power.
        Infinite for an invisible bias and absent for provisional,
        empirical or reading-only weights.
    """

    ids: tuple
    offset: u.Quantity
    tie_change: u.Quantity
    residual_change: u.Quantity
    observable: bool
    redundancy: float
    detectable: u.Quantity | None


def _fraction(response, white, original, contrast):
    """Determine visibility before measuring bias in the working metric."""
    # Whitening can amplify cancellation in I - X G. Test the unweighted
    # contrasts against a roundoff bound for a length-n dot product.
    n = len(original)
    active = np.linalg.norm(contrast, axis=0) > 64 * n * np.finfo(
        float
    ).eps * np.linalg.norm(original, axis=0)
    length = np.where(active, np.linalg.norm(white @ response, axis=0), 0.0)
    ratio = length / np.linalg.norm(white @ original, axis=0)
    return active, length, np.minimum(ratio**2, 1.0)


@dataclass(frozen=True, slots=True, eq=False)
class NetworkReliability:
    """Reliability of one directed tie conditional on a fixed solution.

    Attributes
    ----------
    fit : RelativeNetworkFit
        Unchanged adjustment.
    pair : tuple of str
        Start and end point. Positive changes raise end minus start.
    alpha, power : float
        False positive probability and target detection probability.
    global_p : float or None
        Upper-tail probability of the global chi-square statistic for
        full known covariance and positive degrees of freedom.
    """

    fit: RelativeNetworkFit
    pair: tuple
    alpha: float
    power: float
    global_p: float | None
    _table: pd.DataFrame = field(repr=False)
    _influence: np.ndarray = field(repr=False)
    _response: np.ndarray = field(repr=False)
    _white: np.ndarray = field(repr=False)
    _contrasts: np.ndarray = field(repr=False)

    @property
    def table(self):
        """One row per active observation, including reduced ties.

        ``influence`` is the signed tie change per unit input error.
        ``redundancy`` uses the working covariance metric. With
        correlations these fractions need not sum to the degrees of
        freedom. ``score`` tests a bias in that row allowing the other
        inputs to be correlated. ``p_adjusted`` and ``detectable_ugal``
        use Bonferroni correction over all active rows. Missing values
        mean that calibrated inference is unavailable. A detectable
        magnitude of infinity denotes zero sensitivity.
        """
        return self._table.copy()

    def bias(self, ids, offset):
        """Inject a signed common offset without changing the adjustment.

        Parameters
        ----------
        ids : str or iterable of str
            Distinct active observation IDs for a prespecified pattern.
        offset : pint.Quantity
            Finite scalar gravity, added to every selected observation
            after calibration and height transfer.

        Returns
        -------
        NetworkBias
            Conditional changes with all weights held fixed, including
            any estimated weights. The single-pattern detection test
            excludes any search over other patterns.

        Raises
        ------
        ValueError
            For a missing, repeated or inactive ID or invalid offset.
        """
        ids = (ids,) if isinstance(ids, str) else tuple(ids)
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(self._table.id):
            raise ValueError("Supply distinct active observation IDs")
        if (
            not isinstance(offset, u.Quantity)
            or offset.ndim != 0
            or not np.isfinite(offset.magnitude)
        ):
            raise ValueError("Supply a finite scalar gravity offset")
        delta = offset.to(u.uGal)
        b = self._table.id.isin(ids).to_numpy(dtype=float)
        response = self._response @ b
        active, length, ratio = _fraction(response, self._white, b, self._contrasts @ b)
        if not active:
            response.fill(0.0)
        detectable = None
        if self.fit.chi_square is not None:
            limit = (
                _noncentrality(self.alpha, self.power) / length if active else np.inf
            )
            detectable = limit * u.uGal
        return NetworkBias(
            ids,
            delta,
            (self._influence @ b) * delta,
            response * delta,
            bool(active),
            float(ratio),
            detectable,
        )


def network_reliability(fit, pair, *, alpha=0.05, power=0.8):
    """Assess which input biases can move a tie or escape detection.

    Parameters
    ----------
    fit : RelativeNetworkFit
        Single-epoch least-squares adjustment. Injections assume a fixed
        gain, which excludes Huber fits.
    pair : (str, str)
        Start and end point of the requested gravity difference.
    alpha, power : float, optional
        Significance and target detection probability for two-sided
        tests. Require 0 < alpha < power < 1. Defaults to 0.05 and 0.80.

    Returns
    -------
    NetworkReliability
        Observation influence, residual sensitivity and optional
        Gaussian tests. A flag never changes the selection.

    Raises
    ------
    ValueError, KeyError
        For an invalid fit, point pair, significance or power.

    Notes
    -----
    For gain G and design X an additive error b changes the estimates
    by G b and residuals by R b with R = I − X G. Inputs in the column
    space of X therefore leave no residual signature. Classify these
    directions using orthonormal contrasts of the unweighted design
    so unequal precision cannot change visibility. With supplied
    positive definite covariance C and Gaussian errors, project the
    whitened residuals on the direction L⁻¹ R b where L Lᵀ = C.
    The resulting standard normal score has mean shift equal to the
    amplitude times the norm of that direction for unit b. Invert its
    two-sided power for a detectable magnitude. This tests observation
    bias within the adopted model. Actual changes of station gravity
    require a separate temporal model.

    Examples
    --------
    The Scintrex guide demonstrates ``network_reliability(fit, ("A","B"))``
    for individual readings and a common offset at B.
    """
    if not isinstance(fit, RelativeNetworkFit) or not 0 < alpha < power < 1:
        raise ValueError("Supply a network fit and 0 < alpha < power < 1")
    if fit.huber is not None:
        raise ValueError("Network reliability requires a fixed linear gain")
    start, end = fit.ties([pair]).pairs[0]
    problem = fit.problem
    x = problem.matrix
    cov = problem.working_covariance()
    gain = fit._adjustment.gain
    signs = np.array(
        [
            int(key == ("gravity", end)) - int(key == ("gravity", start))
            for key in problem.labels
        ]
    )
    influence = signs @ gain
    identity = np.eye(len(x))
    white = solve_triangular(np.linalg.cholesky(cov), identity, lower=True)
    response = identity - x @ gain
    contrasts = null_space((x / problem._norms).T).T
    visible, length, redundancy = _fraction(response, white, identity, contrasts)
    table = fit.table.assign(
        influence=influence, redundancy=redundancy, observable=visible
    )
    probability = None
    score = np.full(len(x), np.nan)
    detectable = np.full(len(x), np.nan)
    if fit.chi_square is not None:
        if fit.dof:
            probability = float(chi2.sf(fit.chi_square, fit.dof))
        z = white @ fit.residuals.nominal.magnitude
        score[visible] = (white @ response[:, visible]).T @ z / length[visible]
        detectable[:] = np.inf
        detectable[visible] = _noncentrality(alpha / len(x), power) / length[visible]
    table["score"] = score
    table["p_adjusted"] = np.minimum(1.0, len(x) * 2 * norm.sf(abs(score)))
    table["detectable_ugal"] = detectable
    return NetworkReliability(
        fit,
        (start, end),
        alpha,
        power,
        probability,
        table,
        influence,
        response,
        white,
        contrasts,
    )
