"""Observation screening."""

import numpy as np
from scipy.stats import sigmaclip, t


def sigma_clip_mask(values, sigma=3.0):
    """Return True for values retained by iterative, symmetric sigma clipping.

    Supply one group of observations. The limits use the population standard
    deviation and include observations exactly on either boundary.
    """
    values = np.asarray(values)
    _, lower, upper = sigmaclip(values, low=sigma, high=sigma)
    return (values >= lower) & (values <= upper)


def grubbs_outlier_test(y_i, alpha=0.95):
    """Test a sample for a single outlier at either extreme using Grubbs' test.

    Parameters
    ----------
    y_i : array_like, shape (n,)
        At least three finite observations in the same units. The test
        assumes independent observations from an approximately normal
        population, apart from the possible outlier.
    alpha : float, optional
        Confidence level strictly between 0 and 1. The default of 0.95
        corresponds to a two-sided significance level of 0.05.

    Returns
    -------
    scores : numpy.ndarray, shape (n,)
        Absolute deviations from the mean divided by the sample standard
        deviation, in observation order. Only the maximum is tested.
    critical : float
        Dimensionless two-sided critical value.
    no_outliers : bool
        True when the maximum score does not exceed the critical value.
        False flags the candidate for review. No observations are removed.
    index : int
        Zero-based position of the first maximum, even when the test
        retains the sample.

    Raises
    ------
    ValueError
        If the sample is not a finite real vector of at least three values,
        has zero spread, or the confidence level is outside the valid range.

    Notes
    -----
    The significance level in the two-sided formula [1]_ is ``1 - alpha``.
    The Student t critical value uses ``n - 2`` degrees of freedom and upper
    tail probability ``(1 - alpha) / (2 * n)``.

    References
    ----------
    .. [1] NIST/SEMATECH e-Handbook of Statistical Methods, §1.3.5.17.1,
       Grubbs' Test for Outliers.
       https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h1.htm

    Examples
    --------
    >>> from gmeterpy.analysis import grubbs_outlier_test
    >>> scores, critical, no_outliers, index = grubbs_outlier_test([0, 1, 2, 12])
    >>> no_outliers, index
    (False, 3)
    """
    if np.ndim(alpha) != 0 or not 0 < alpha < 1:
        raise ValueError("alpha must be a confidence level between 0 and 1")
    if np.iscomplexobj(y_i) or np.ma.is_masked(y_i):
        raise ValueError("Expected real, unmasked observations")

    values = np.asarray(y_i, dtype=float)
    if values.ndim != 1 or values.size < 3 or not np.isfinite(values).all():
        raise ValueError("Expected a 1-D sample of at least three finite observations")

    spread = values.std(ddof=1)
    if np.all(values == values[0]) or spread == 0 or not np.isfinite(spread):
        raise ValueError("Expected a finite, nonzero sample standard deviation")

    scores = np.abs(values - values.mean()) / spread
    index = int(scores.argmax())

    n = values.size
    tcrit = t.isf((1 - alpha) / (2 * n), n - 2)
    critical = (n - 1) / np.sqrt(n) * np.sqrt(tcrit**2 / (n - 2 + tcrit**2))
    no_outliers = bool(scores[index] <= critical)

    return [scores, float(critical), no_outliers, index]


def tau_outlier_test(x, scale=1.0, alpha=0.05):
    dof = x.size
    t_half_alpha = t.ppf(1 - alpha / 2, dof - 1)
    tau_half_alpha = t_half_alpha * np.sqrt(dof)
    tau_half_alpha /= np.sqrt(dof - 1 + t_half_alpha**2)
    return np.abs(x) / scale <= tau_half_alpha
