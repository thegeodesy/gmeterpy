"""Observation screening."""

import numpy as np
from scipy.stats import sigmaclip, t


def sigma_clip_mask(values, sigma=3.0):
    """Return True for values retained by iterative, symmetric sigma clipping.

    Parameters
    ----------
    values : array_like
        One group of real observations in a common unit.
    sigma : float, optional
        Positive limit in population standard deviations. Default is 3.

    Returns
    -------
    numpy.ndarray
        Boolean mask with the shape of the input.

    Notes
    -----
    Each iteration includes both limits. For finite real observations
    the comparison uses the stored values exactly, avoiding rounding of
    the mean and limits at the scale of absolute gravity.

    Examples
    --------
    >>> sigma_clip_mask([0.0] * 9 + [0.03]).sum().item()
    10
    """
    values = np.asarray(values)
    if (
        values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
        or not np.isfinite(sigma)
        or sigma <= 0
    ):
        _, lower, upper = sigmaclip(values, low=sigma, high=sigma)
        return (values >= lower) & (values <= upper)

    # Integer and binary floating-point observations share a power-of-two
    # denominator. The common scale cancels from the clipping inequality.
    samples = values.ravel().tolist()
    if values.dtype.kind == "f":
        ratios = [x.as_integer_ratio() for x in samples]
        scale = max((q for _, q in ratios), default=1)
        samples = [p * (scale // q) for p, q in ratios]

    sigma = np.asarray(sigma).item()
    numerator, denominator = sigma.as_integer_ratio()
    active = list(range(len(samples)))
    while active:
        n = len(active)
        total = sum(samples[i] for i in active)
        # n² times the population variance, in scaled units.
        spread = n * sum(samples[i] ** 2 for i in active) - total**2
        limit = numerator**2 * spread
        retained = [
            i for i in active if ((n * samples[i] - total) * denominator) ** 2 <= limit
        ]
        if len(retained) == n:
            break
        active = retained

    keep = np.zeros(values.size, dtype=bool)
    keep[active] = True
    return keep.reshape(values.shape)


def tau_outlier_test(x, scale=1.0, alpha=0.05):
    dof = x.size
    t_half_alpha = t.ppf(1 - alpha / 2, dof - 1)
    tau_half_alpha = t_half_alpha * np.sqrt(dof)
    tau_half_alpha /= np.sqrt(dof - 1 + t_half_alpha**2)
    return np.abs(x) / scale <= tau_half_alpha
