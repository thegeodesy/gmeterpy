"""Injected errors, Gaussian detection and replay of empirical weighting."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import chi2, norm
from thegeodesy import u

from gmeterpy.analysis import (
    NetworkRevision,
    RelativeGravityModel,
    RelativeTieBlock,
    fit_calibrated_traverse,
    network_reliability,
)
from gmeterpy.meters.scintrex import NoiseRecord, ScintrexCG5, ScintrexCG6, apply_noise

MODEL = RelativeGravityModel(reference="A", drift="none", weighting="covariance")


def test_invisible_shift_and_detection(prepared):
    a = prepared("ABBA", [0, 9, 11, 0])
    fit = MODEL.adjust([a], epoch="week")
    study = network_reliability(fit, ("A", "B"))
    table = study.table
    assert_allclose(table.redundancy, 0.5)
    assert_allclose(table.influence, [-0.5, 0.5, 0.5, -0.5], atol=1e-13)
    assert_allclose(table.score, [0, -np.sqrt(2), np.sqrt(2), 0], atol=1e-9)
    assert_allclose(table.p_adjusted[1], 8 * norm.sf(np.sqrt(2)))
    assert_allclose(study.global_p, chi2.sf(2, 2))
    z = norm.isf(0.05 / 8)
    mu = table.detectable_ugal.iloc[1] * np.sqrt(0.5)
    assert_allclose(norm.sf(z - mu) + norm.sf(z + mu), 0.8, atol=1e-12)
    partial = study.bias(table.id[1], 0.009 * u.mGal)
    assert (
        partial.observable
        and partial.detectable.magnitude < table.detectable_ugal.iloc[1]
    )
    assert_allclose(partial.residual_change.magnitude, [0, 4.5, -4.5, 0], atol=1e-12)
    assert_allclose(partial.tie_change.magnitude, 4.5)

    all_b = study.bias(table.loc[table.point == "B", "id"], 9 * u.uGal)
    assert not all_b.observable and np.isinf(all_b.detectable.magnitude)
    assert_allclose(all_b.tie_change.magnitude, 9)
    assert_allclose(all_b.residual_change.magnitude, 0, atol=1e-13)
    trial = MODEL.adjust([prepared("ABBA", [0, 18, 20, 0])], epoch="week")
    assert_allclose(
        trial.residuals.nominal.magnitude, fit.residuals.nominal.magnitude, atol=1e-8
    )
    assert_allclose(
        (trial.ties().gravity - fit.ties().gravity).nominal.magnitude, 9, atol=1e-8
    )
    assert_allclose(
        network_reliability(fit, ("B", "A")).table.influence, -table.influence
    )
    with pytest.raises(ValueError, match="IDs"):
        study.bias([table.id[0]] * 2, 1 * u.uGal)
    with pytest.raises(ValueError, match="finite"):
        study.bias(table.id[0], np.nan * u.uGal)
    with pytest.raises(ValueError, match="power"):
        network_reliability(fit, ("A", "B"), power=0.04)


@pytest.mark.parametrize("meter", [ScintrexCG5, ScintrexCG6])
@pytest.mark.parametrize("sigma", [1e-6, 1e6])
def test_visibility_is_independent_of_precision(prepared, meter, sigma):
    data = prepared(
        "ABBA", [1, 11, 13, 3], meter=meter, error=[sigma, 1, sigma, 1] * u.uGal
    )
    fit = replace(MODEL, drift="linear").adjust([data], epoch="week")
    study = network_reliability(fit, ("A", "B"))
    ids = study.table.loc[study.table.point == "B", "id"]

    common = study.bias(ids, 9 * u.uGal)

    assert not common.observable and np.isinf(common.detectable.magnitude)
    assert common.redundancy == 0
    assert_array_equal(common.residual_change.magnitude, np.zeros(4))
    # Allow for the loss of precision in the weighted gain at 1:10^6.
    assert_allclose(common.tie_change.magnitude, 9, atol=1e-7, rtol=0)
    assert study.bias(ids.iloc[0], 9 * u.uGal).observable


def test_correlated_response_and_reduced_inputs(prepared):
    a = prepared("AAABBA", [1, 2, 1, 14, 15, 6])
    record = NoiseRecord(
        meter=a.traverse.meter,
        configuration="demo",
        duration=60 * u.s,
        valid_from="2019-12-31",
        valid_until="2020-01-02",
        reference="test",
        installation_std=2 * u.uGal,
        serial_std=0.5 * u.uGal,
        decay=2 * u.h,
    )
    b = prepared("ABBA", [0, 15, 16, 2], meter=ScintrexCG6)
    block = RelativeTieBlock.from_loop(
        fit_calibrated_traverse(b, drift="linear").ties(), name="B", epoch="week"
    )
    fit = replace(MODEL, drift="linear").adjust(
        [apply_noise(a, [record])], ties=[block], epoch="week"
    )
    study = network_reliability(fit, ("A", "B"))
    p = fit.problem
    x = p.matrix
    w = np.linalg.inv(p.working_covariance())
    gain = np.linalg.solve(x.T @ w @ x, x.T @ w)
    q = w - w @ x @ gain
    assert_allclose(study.table.redundancy, np.diag(q) / np.diag(w), atol=1e-11)
    assert_allclose(
        study.table.score,
        w @ fit.residuals.nominal.magnitude / np.sqrt(np.diag(q)),
        atol=1e-10,
    )
    assert_allclose(study.table.influence, gain[0], atol=1e-12)
    assert_allclose(study.bias("tie:B:0", 1 * u.uGal).tie_change.magnitude, gain[0, -1])
    assert_allclose(np.trace(np.linalg.solve(w, q)), fit.dof)


def test_no_redundancy_and_provisional(prepared):
    a = prepared("AB", [1, 10])
    check = network_reliability(MODEL.adjust([a], epoch="e"), ("A", "B"))
    assert check.global_p is None
    assert not check.table.observable.any()
    assert check.table.score.isna().all()
    assert np.isinf(check.table.detectable_ugal).all()
    b = prepared("ABBA", [1, 10, 14, 2], error=None)
    raw = replace(MODEL, weighting="setup").adjust([b], epoch="e")
    provisional = network_reliability(raw, ("A", "B"))
    assert provisional.table.observable.all()
    assert provisional.table.detectable_ugal.isna().all()
    assert provisional.bias(b.traverse.readings.ids[:1], 1 * u.uGal).detectable is None


def test_estimated_trial_review_and_replay(prepared):
    a = prepared("AABBAABBAA", [0, 2, 10, 12, 8, 10, 18, 20, 4, 6], reverse=True)
    b = prepared(
        "AABBAABBAA", [30, 33, 41, 44, 35, 39, 51, 52, 37, 38], meter=ScintrexCG6
    )
    model = replace(MODEL, weighting="reml", reml_terms=["reading", "installation"])
    problem = model.bind([a, b], epoch="week")
    assert not problem.weighting().estimated.any()
    with pytest.raises(ValueError, match="first"):
        problem.working_covariance()
    base = NetworkRevision.start([a, b], model=MODEL, epoch="week", reason="Physical")
    original = base.fit.parameters.nominal.magnitude.copy()
    trial = base.revise(model=model, reason="Estimate on retained readings")
    fit = trial.fit
    assert (
        fit.problem.variance_fit.converged and fit.problem.weighting().estimated.all()
    )
    assert fit.chi_square is None
    assert network_reliability(fit, ("A", "B")).table.score.isna().all()
    x = fit.problem.matrix
    w = np.linalg.inv(fit.problem.working_covariance())
    gain = np.linalg.solve(x.T @ w @ x, x.T @ w)
    assert_allclose(
        fit.conditional_covariance().magnitude, np.linalg.inv(x.T @ w @ x), atol=1e-10
    )
    assert_allclose(fit.covariance().magnitude, gain @ gain.T, atol=1e-11)
    assert_allclose(
        trial.compare(base).covariance().magnitude,
        [[np.sum((gain[0] - np.linalg.pinv(x)[0]) ** 2)]],
        atol=1e-12,
    )
    assert_array_equal(base.fit.parameters.nominal.magnitude, original)
    with pytest.raises(ValueError, match="trial"):
        base.fit.conditional_covariance()
    edited = trial.revise(reject=a.traverse.readings.ids[1], reason="first selection")
    replay = NetworkRevision.replay([b, a], edited.recipe())
    assert_allclose(
        replay.fit.parameters.nominal.magnitude,
        edited.fit.parameters.nominal.magnitude,
        atol=1e-10,
    )
    assert_allclose(
        replay.compare(base).covariance().magnitude,
        edited.compare(base).covariance().magnitude,
        atol=1e-11,
    )
    assert not np.allclose(
        replay.fit.problem.variance_fit.estimates, fit.problem.variance_fit.estimates
    )
    with pytest.raises(ValueError, match="only"):
        replace(model, weighting="reading")
    with pytest.raises(ValueError, match="identifiable"):
        model.adjust([prepared("ABA", [1, 2, 4])], epoch="e")


def test_valid_contrasts_can_give_singular_weights(prepared):
    # The lone A reading is exact under the fitted zero installation
    # variance. The two separate B stops still have a regular contrast.
    item = prepared("ABB", [1, 11, 11], starts=[2], error=[0, 1, 1] * u.uGal)
    base = NetworkRevision.start(
        [item],
        model=replace(MODEL, weighting="equal"),
        epoch="week",
        reason="Initial check",
    )
    trial = replace(MODEL, weighting="reml", reml_terms=["installation"])
    with pytest.raises(ValueError, match="REML converged on the contrasts"):
        base.revise(model=trial, reason="Test boundary")
    assert base.history == (base,)
