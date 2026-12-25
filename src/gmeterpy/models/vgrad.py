"""Gravity differences predicted by a vertical gravity profile."""

import itertools

import numpy as np


def polynomial_vgg_correction(h1, h2, p):
    """Predict the signed gravity change from height `h1` to height `h2`.

    Parameters
    ----------
    h1, h2 : float or numpy.ndarray
        Initial and target heights in the units and reference of the
        fitted profile. Array shapes must be broadcastable.
    p : callable
        Profile returning gravity for each height, such as a NumPy
        polynomial. Its constant term cancels.

    Returns
    -------
    float or numpy.ndarray
        Add this difference to gravity at `h1` to transfer it to `h2`.
        The result has the gravity units of `p` and the broadcast shape.

    Examples
    --------
    >>> import numpy as np
    >>> from gmeterpy.models import polynomial_vgg_correction
    >>> profile = np.poly1d([2.0, -300.0, 0.0])
    >>> float(polynomial_vgg_correction(0.5, 1.0, profile))
    -148.5
    """
    return p(h2) - p(h1)


def polynomial_vgg_correction_uncertainty(h1, h2, cov_params):
    """Propagate profile coefficient covariance to a gravity difference.

    Parameters
    ----------
    h1, h2 : float or numpy.ndarray
        Initial and target heights in the reference and units of the fit.
        Array shapes must be broadcastable.
    cov_params : pandas.DataFrame
        Square covariance matrix with matching row and column labels,
        ordered from the linear coefficient to the highest power of
        height. Exclude any constant terms and run offsets.

    Returns
    -------
    float or numpy.ndarray
        Standard uncertainty of the predicted change, in the gravity
        units of the fit. Each pair of heights is treated as exact.
        The calculation includes covariance between coefficients and
        excludes the uncertainty of the gravity observation itself.
    """
    # u = abs(h2 - h1) * np.sqrt(cov_params['a']['a'] +
    #              (h2 + h1) ** 2 * cov_params['b']['b'] +
    #                           2 * (h2 + h1) * cov_params['a']['b'])

    # https://en.wikipedia.org/wiki/Propagation_of_uncertainty
    a = {
        coeff: h2 ** (n + 1) - h1 ** (n + 1)
        for n, coeff in enumerate(cov_params.columns)
    }
    u = np.sum(
        [
            a[c1] * a[c2] * cov_params[c1][c2]
            for c1, c2 in itertools.product(cov_params.columns, repeat=2)
        ],
        axis=0,
    )
    return np.sqrt(u)
