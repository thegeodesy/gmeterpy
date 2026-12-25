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


def tau_outlier_test(x, scale=1.0, alpha=0.05):
    dof = x.size
    t_half_alpha = t.ppf(1 - alpha / 2, dof - 1)
    tau_half_alpha = t_half_alpha * np.sqrt(dof)
    tau_half_alpha /= np.sqrt(dof - 1 + t_half_alpha**2)
    return np.abs(x) / scale <= tau_half_alpha
