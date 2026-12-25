"""Estimation, adjustment and statistics for gravity observations."""

from .adjustment import AdjustmentResults
from .averaging import arithmetic_mean, weighted_mean
from .descriptive import rms
from .interpolation import interpolate
from .lstsq import lstsqadj, lstsqadj_free_datum
from .rejection import grubbs_outlier_test, sigma_clip_mask, tau_outlier_test
from .vgrad import fit_floating_gravity, fit_gravity, fit_gravity_differences

__all__ = [
    "AdjustmentResults",
    "arithmetic_mean",
    "fit_floating_gravity",
    "fit_gravity",
    "fit_gravity_differences",
    "grubbs_outlier_test",
    "interpolate",
    "lstsqadj",
    "lstsqadj_free_datum",
    "rms",
    "sigma_clip_mask",
    "tau_outlier_test",
    "weighted_mean",
]
