"""Regression tests for robust trajectory fitting at nanometre residual scales."""

import numpy as np
import pytest
import statsmodels.api as sm

from gmeterpy.meters.freefall import FreeFallDrop
from gmeterpy.meters.freefall._robust import fit_robust


def alternating_drop():
    """An undamped Andrews fit alternates between two trajectories."""
    t = np.linspace(0, 0.2, 7)
    noise = np.array([0, -1, 3, -5, -2, 2, 4])
    return t, 0.45 * t + 9.81 * t**2 / 2 + noise * 1e-9


@pytest.mark.parametrize("factor", [1.0, 1e-3, 1e3])
def test_andrews_fixed_point_is_independent_of_position_scale(factor):
    t, z = alternating_drop()

    fit = FreeFallDrop(t, factor * z).fit(model="RLM")
    stats = fit.stats_results
    history = stats.fit_history

    # Independent solution of the three Andrews score equations on the
    # integer noise above, with time divided by 0.2 s. The fitted coefficient
    # of (t / 0.2)**2 / 2 is 46.659387797539 nm.
    expected = 981000000 + 46.659387797539 * 0.1 / 0.2**2
    assert abs(fit.results["g0"] / factor - expected) < 0.0005
    assert abs(fit.results["err"] / factor - 56.33246) < 0.0005
    assert history["damped"] > 0
    assert history["relative_step"][-1] <= 1e-8
    np.testing.assert_array_equal(stats.params, history["params"][-1])
    np.testing.assert_allclose(
        stats.weights, stats.model.M.weights(stats.resid / stats.scale), atol=1e-6
    )


def test_custom_norm_and_gradient_match_fit_on_noise_in_nanometres():
    t = np.linspace(0, 0.2, 60)
    gradient = 3e-6
    design = np.column_stack(
        (
            t * (1 + gradient * t**2 / 6),
            0.5 * t**2 * (1 + gradient * t**2 / 12),
            1 + gradient * t**2 / 2,
        )
    )
    params = np.array([0.45, 9.81, 0.1])
    noise = np.sin(130 * t)
    noise[9] = 30
    norm = sm.robust.norms.HuberT()
    reference = sm.RLM(noise, design, M=norm).fit(conv="coefs", tol=1e-10, maxiter=200)

    drop = FreeFallDrop(t, design @ params + noise * 1e-9)
    fit = drop.fit(model="RLM", gradient=gradient, M=norm)

    stats = fit.stats_results
    np.testing.assert_allclose(
        stats.params, params + reference.params * 1e-9, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        stats.cov_params(), reference.cov_params() * 1e-18, rtol=1e-5, atol=0
    )
    assert abs(fit.results["err"] - reference.bse[1] * 0.1) < 0.0001


def test_exact_drop_has_zero_scatter():
    t = np.linspace(0, 0.2, 20)
    drop = FreeFallDrop(t, 0.45 * t + 9.81 * t**2 / 2)

    fit = drop.fit(model="RLM")

    assert abs(fit.results["g0"] - 981000000) < 0.0001
    assert fit.results["err"] == 0
    np.testing.assert_array_equal(fit.stats_results.weights, np.ones_like(t))


def test_iteration_limit_cannot_return_an_unconverged_gravity():
    t, z = alternating_drop()
    design = np.column_stack((t, t**2 / 2, np.ones_like(t)))

    with pytest.raises(RuntimeError, match="did not converge in 2 iterations"):
        fit_robust(z, design, sm.robust.norms.AndrewWave(), maxiter=2)


@pytest.mark.parametrize(
    ("time", "distance", "message"),
    [
        (np.ones(7), np.arange(7), "independent crossings"),
        (np.arange(7), np.full(7, np.nan), "finite crossing"),
        # Orthogonal to every quadratic with a majority of zero residuals.
        (np.arange(10), np.array([1, -3, 3, -1, 0, 0, 0, 0, 0, 0]), "residual scale"),
    ],
)
def test_degenerate_fit(time, distance, message):
    with pytest.raises(ValueError, match=message):
        FreeFallDrop(time, distance).fit(model="RLM")


@pytest.mark.parametrize("weight", [np.nan, -1, 0])
def test_invalid_or_singular_reweighting(weight):
    class ConstantWeight(sm.robust.norms.AndrewWave):
        def weights(self, z):
            return np.full_like(z, weight)

    t, z = alternating_drop()

    with pytest.raises(ValueError, match=r"weights|independent crossings"):
        FreeFallDrop(t, z).fit(model="RLM", M=ConstantWeight())
