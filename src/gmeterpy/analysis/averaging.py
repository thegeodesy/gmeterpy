"""Means and standard uncertainties for one group of observations."""

import numpy as np


def _inputs(values, uncertainties, method):
    values = np.asarray(values)
    uncertainties = np.asarray(uncertainties)
    if values.ndim != 1 or not values.size or values.shape != uncertainties.shape:
        raise ValueError("Expected two nonempty 1-D arrays of equal length")
    if method not in ("external", "propagated"):
        raise ValueError("method must be 'external' or 'propagated'")
    if np.issubdtype(uncertainties.dtype, np.integer):
        uncertainties = uncertainties.astype(float)
    return values, uncertainties


def weighted_mean(values, uncertainties, *, method="external"):
    """Return the inverse-variance weighted mean and its standard uncertainty.

    Supply one positive standard uncertainty per observation. The external
    method uses relative weights and estimates a common variance factor from
    the weighted residuals with n - 1 degrees of freedom. The propagated
    method assumes uncorrelated inputs and uses their absolute uncertainties.
    A single observation retains its supplied uncertainty with either method.
    """
    values, uncertainties = _inputs(values, uncertainties, method)
    if values.size == 1:
        return values[0], uncertainties[0]

    weights = 1 / uncertainties**2
    mean = np.average(values, weights=weights)
    if method == "external":
        uncertainty = np.sqrt(
            np.sum(weights * (values - mean) ** 2)
            / ((values.size - 1) * np.sum(weights))
        )
    else:
        uncertainty = 1 / np.sqrt(np.sum(weights))
    return mean, uncertainty


def arithmetic_mean(values, uncertainties, *, method="propagated"):
    """Return the equally weighted mean and its standard uncertainty.

    The propagated method combines the supplied standard uncertainties of
    uncorrelated observations. The external method uses the sample standard
    deviation divided by the square root of the number of observations.
    A single observation retains its supplied uncertainty with either method.
    """
    values, uncertainties = _inputs(values, uncertainties, method)
    if values.size == 1:
        return values[0], uncertainties[0]

    mean = np.mean(values)
    if method == "propagated":
        uncertainty = np.sqrt(np.sum(uncertainties**2)) / values.size
    else:
        uncertainty = np.std(values, ddof=1) / np.sqrt(values.size)
    return mean, uncertainty
