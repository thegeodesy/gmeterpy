"""Observation screening."""

import numpy as np
from scipy.stats import sigmaclip


def sigma_clip_mask(values, sigma=3.0):
    """Return True for values retained by iterative, symmetric sigma clipping.

    Supply one group of observations. The limits use the population standard
    deviation and include observations exactly on either boundary.
    """
    values = np.asarray(values)
    _, lower, upper = sigmaclip(values, low=sigma, high=sigma)
    return (values >= lower) & (values <= upper)
