"""Compare Gaussian error contrasts with ANOVA and direct likelihood."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import minimize_scalar
from thegeodesy import u

from gmeterpy.analysis import (
    RelativeGravityModel,
    fit_reml,
    reml_objective,
    scintrex_variances,
    variance_design,
)


def balanced(centres):
    y = np.repeat(centres, 2) + np.tile([-1, 1], len(centres))
    x = np.ones((len(y), 1))
    shapes = {
        "white": np.eye(len(y)),
        "setup": np.kron(np.eye(len(centres)), np.ones((2, 2))),
    }
    return variance_design(y * u.uGal, x, shapes)


def test_interior_and_profile():
    d = balanced([0, 4, 8])
    result = fit_reml(d, start={"white": 3e-6 * u.mGal**2, "setup": 0})
    assert result.converged
    assert_allclose(result.estimates, [2, 15], rtol=1e-9)
    assert not result.table.boundary.any()
    # Independent within/between sums of squares with 3 and 2 df.
    expected = np.array([[8 / 3, -4 / 3], [-4 / 3, 256 + 2 / 3]])
    assert_allclose(result.parameter_covariance, expected, rtol=1e-9)
    assert_allclose(result.table["std"], np.sqrt(np.diag(expected)))
    assert_allclose(result.covariance().magnitude, 2 * np.eye(6) + 15 * d.shapes[1])
    profile = result.profile("setup", [0, 15, 24])
    assert profile.converged.all()
    assert_allclose(profile.deviance[1], 0, atol=1e-10)
    assert min(profile.deviance[0], profile.deviance[2]) > 0

    # Independent likelihood in original observation coordinates.
    cov = result.covariance().magnitude
    x = d.matrix
    w = np.linalg.inv(cov)
    p = w - w @ x @ np.linalg.solve(x.T @ w @ x, x.T @ w)
    expected = 0.5 * (
        np.linalg.slogdet(cov)[1]
        + np.linalg.slogdet(x.T @ w @ x)[1]
        - np.linalg.slogdet(x.T @ x)[1]
        + d.values @ p @ d.values
    )
    assert_allclose(result.objective, expected, rtol=0, atol=1e-11)


def test_boundary_and_missing_information():
    d = balanced([0, 0, 0])
    result = fit_reml(d)
    assert result.converged and result.table.boundary.tolist() == [False, True]
    assert_allclose(result.estimates, [6 / 5, 0], atol=1e-8)
    assert result.parameter_covariance is None and result.table["std"].isna().all()
    assert not result.profile("white", [0]).converged.iloc[0]
    with pytest.raises(ValueError, match="support"):
        reml_objective(d, dict(white=0, setup=2))
    with pytest.raises(ValueError, match="grid"):
        result.profile("white", [-1])
    with pytest.raises(ValueError, match="known"):
        result.profile("x", [1])
    with pytest.raises(ValueError, match="limit"):
        fit_reml(d, max_iterations=0)
    tied = variance_design(
        [1, 3, 4] * u.uGal, np.ones((3, 1)), {"a": np.eye(3), "b": np.eye(3)}
    )
    with pytest.raises(ValueError, match="identifiable"):
        fit_reml(tied)


def test_network_heterogeneous_and_nonconvergence(prepared):
    item = prepared(
        "AABBAABBA", [0, 2, 11, 12, 22, 23, 14, 15, 4], error=np.arange(1, 10) * u.uGal
    )
    p = RelativeGravityModel(reference="A", drift="linear").bind([item], epoch="t")
    d = scintrex_variances(p, terms=["installation"])
    original = p.working_covariance()
    trial = fit_reml(d, max_iterations=1)
    assert not trial.converged and "limit" in trial.message
    with pytest.raises(ValueError, match="unconverged"):
        trial.covariance()
    result = fit_reml(d)
    assert result.converged
    assert_array_equal(original, p.working_covariance())
    k = d.labels[0]
    val = minimize_scalar(
        lambda x: reml_objective(d, {k: x}),
        method="bounded",
        bounds=(0, 1e3),
        options={"xatol": 1e-9},
    )
    assert_allclose(result.objective, val.fun, atol=1e-8, rtol=0)


def test_repeated_surveys_and_reordering():
    d = balanced(np.zeros(60))
    rng = np.random.default_rng(105)
    truth = np.array([4.0, 9.0])
    covariance = d.covariance(dict(zip(d.labels, truth, strict=True))).magnitude
    samples = (
        rng.standard_normal((40, len(d.values))) @ np.linalg.cholesky(covariance).T
    )
    estimates = []
    for y in samples:
        result = fit_reml(replace(d, values=y))
        assert result.converged
        estimates.append(result.estimates)
    # Four Monte Carlo standard errors from the two independent mean squares.
    se = np.sqrt(
        np.array([2 * 4**2 / 60, 2 * 11**2 / 59 + 2 * 4**2 / 240]) / len(samples)
    )
    assert np.all(abs(np.mean(estimates, axis=0) - truth) < 4 * se)

    ix = rng.permutation(len(y))
    shuffled = variance_design(
        y[ix] * u.uGal,
        d.matrix[ix],
        {k: m[np.ix_(ix, ix)] for k, m in zip(d.labels, d.shapes, strict=True)},
    )
    assert_allclose(fit_reml(shuffled).estimates, result.estimates, rtol=1e-8)


def test_profile_can_leave_a_boundary():
    d = variance_design(
        [0.5, 2] * u.uGal, np.empty((2, 0)), {"A": np.eye(2), "B": np.diag([2, 1])}
    )
    result = fit_reml(d)
    assert result.converged
    assert_allclose(result.estimates, [2.125, 0], atol=1e-8)
    profile = result.profile("A", [0])
    expected = reml_objective(d, dict(A=0, B=2.0625))
    assert_allclose(profile.deviance, [2 * (expected - result.objective)], atol=1e-9)


def test_contrast_scales():
    d = variance_design(
        [1e-8, 10] * u.uGal,
        np.empty((2, 0)),
        {"x": np.diag([1e-16, 0]) * u.uGal**2, "y": np.diag([0, 100]) * u.uGal**2},
    )
    r = fit_reml(d)
    assert r.converged
    assert_allclose(r.estimates, [1, 1])
    assert_allclose(r.parameter_covariance, 2 * np.eye(2))
    assert_allclose(r.objective, 1 + np.log(1e-7))
