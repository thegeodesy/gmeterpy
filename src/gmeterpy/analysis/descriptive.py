"""Descriptive statistics."""

import numpy as np


def rms(x):
    """Return the root mean square of floating-point observations."""
    return np.sqrt(np.mean(x**2))
