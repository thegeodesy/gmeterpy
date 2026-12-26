"""Robust fitting of small position residuals in a free-fall trajectory."""

import numpy as np
from statsmodels.robust.robust_linear_model import RLM, RLMResults, RLMResultsWrapper
from statsmodels.robust.scale import mad


def _solve(design, response):
    solution, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    if rank < design.shape[1]:
        raise ValueError("Insufficient independent crossings for the robust fit")
    return solution


def fit_robust(distance, design, norm, *, tol=1e-8, maxiter=500):
    """Fit a trajectory by iteratively reweighted least squares.

    A bounded loss can be flat while the fitted gravity is still changing.
    Test the largest proposed position change in units of residual scale.
    The scale uses the same zero-centred, normal-consistent MAD as RLM.
    """
    design = np.asarray(design, dtype=float)
    distance = np.asarray(distance, dtype=float)
    if not np.isfinite(design).all() or not np.isfinite(distance).all():
        raise ValueError("Robust fitting requires finite crossing times and positions")

    model = RLM(distance, design, M=norm)
    y = model.endog
    factors = np.max(np.abs(design), axis=0)
    if np.any(factors == 0):
        raise ValueError("Insufficient independent crossings for the robust fit")
    X = design / factors

    # Keep nanometre-scale adjustments separate from the initial trajectory.
    # Adding each update directly to g can round it away before convergence.
    initial = _solve(X, y)
    residual = y - X @ initial
    offset = np.zeros_like(initial)
    previous = None
    # Allow for roundoff when removing the three fitted terms.
    floor = 32 * np.finfo(float).eps * np.max(np.abs(y))
    history = {"params": [np.inf], "scale": [], "relative_step": [], "damped": 0}

    for _ in range(maxiter):
        params = (initial + offset) / factors
        r = residual - X @ offset
        scale = mad(r, center=0)
        history["params"].append(params)
        history["scale"].append(scale)

        # An exactly quadratic drop has no scatter to standardize.
        if np.max(np.abs(r)) <= floor:
            scale = 0.0
            weights = np.ones_like(r)
            history["scale"][-1] = scale
            history["relative_step"].append(0.0)
            break
        if not np.isfinite(scale) or scale <= floor:
            raise ValueError("Cannot estimate the residual scale of the robust fit")

        weights = np.asarray(model.M.weights(r / scale))
        if weights.shape != r.shape:
            raise ValueError("Expected one robust weight per crossing")
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("Robust weights must be finite and nonnegative")
        root = np.sqrt(weights)
        step = _solve(X * root[:, None], r * root)
        change = X @ step
        relative = np.max(np.abs(change)) / scale
        history["relative_step"].append(relative)
        if relative <= tol:
            break

        # Re-estimating MAD can make successive fits alternate. Relax only
        # reversing updates and always check the undamped step above.
        if previous is not None and change @ previous < 0:
            step *= 0.5
            history["damped"] += 1
        offset += step
        previous = change
    else:
        raise RuntimeError(
            f"Robust free-fall fit did not converge in {maxiter} iterations"
        )

    # Construct the usual statsmodels result on the original design. H1
    # covariance uses the final residuals, robust norm and scale in metres.
    model.weights = weights
    model.scale = scale
    model.cov = "H1"
    model.scale_est = "mad"
    result = RLMResults(model, params, model.normalized_cov_params, scale)
    history["iteration"] = len(history["relative_step"])
    result.fit_history = history
    result.fit_options = dict(
        cov="H1", scale_est="mad", norm=type(model.M).__name__, conv="relative_step"
    )
    return RLMResultsWrapper(result)
