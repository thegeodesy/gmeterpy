"""Analytic and independent controls for two native relative readers."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from thegeodesy import u

from gmeterpy.analysis import LoopRankError, fit_relative_loop
from gmeterpy.models import VerticalGravityProfile

# Around 100,000 µGal the input conversion and subtraction lose a few
# 1e-11 µGal ulps. These controls allow 2e-9 µGal including the solve.
ATOL = 2e-9


def test_symmetric_repeats_and_datum(traverse):
    obs = traverse()
    fit = fit_relative_loop(obs, drift="linear")
    assert fit.points == ("A", "B", "C")
    assert (fit.rank, fit.dof) == (4, 2)
    assert fit.reference == "A"
    assert_allclose(fit.gravity.nominal.magnitude, [0, 17, -23], atol=ATOL, rtol=0)
    assert_allclose(fit.zero.nominal.m_as(u.mGal), 102, atol=ATOL / 1000, rtol=0)
    assert_allclose(fit.drift_rate.nominal.m_as(u.uGal / u.h), 2, atol=ATOL, rtol=0)
    assert_allclose(fit.table.residual_ugal, 0, atol=ATOL)
    assert_allclose(
        fit.gravity.covariance(fit.gravity).magnitude,
        [[0, 0, 0], [0, 4, 2], [0, 2, 4]],
        atol=1e-13,
        rtol=0,
    )
    assert_allclose(fit.covariance()[-1, -1], 4 / 17.5, rtol=1e-13)
    assert_allclose(fit.table.leverage.sum(), 4.0, rtol=1e-13)
    assert fit.chi_square < 1e-17

    other = fit_relative_loop(
        obs.take(reversed(obs.ids)), drift="linear", reference="B"
    )
    assert_allclose(other.gravity.nominal.magnitude, [-17, 0, -40], atol=ATOL, rtol=0)
    assert_array_equal(other.covariance(), fit.covariance())
    pd.testing.assert_frame_equal(fit.table, other.table)
    assert (fit.zero - other.indications[0]).uncertainty.std.magnitude == 0


@pytest.mark.parametrize("weighting", ["uncertainty", "equal"])
def test_asymmetric_errors_against_normal_equations(traverse, weighting):
    s = np.array([4, 2, 1, 3, 1, 5], dtype=float)
    times = np.array([0, 1, 2, 6, 7, 10])
    extra = np.array([3, 2, -1, 4, 1, 0])
    obs = traverse(hours=times, noise=extra, errors=s * u.uGal)
    fit = fit_relative_loop(obs, drift="linear", weighting=weighting)

    # Solve the small well-conditioned control in a different basis.
    stations = np.eye(3)[[0, 1, 2, 2, 1, 0]]
    x = np.column_stack((stations, times))
    w = np.diag(1 / s**2 if weighting == "uncertainty" else np.ones(6))
    gain = np.linalg.solve(x.T @ w @ x, x.T @ w)
    truth = np.array([102000, 102017, 101977, 2]) + gain @ extra
    projection = np.eye(6) - x @ gain
    residuals = projection @ extra
    assert_allclose(fit.indications.nominal.magnitude, truth[:3], rtol=0, atol=ATOL)
    assert_allclose(fit.drift_rate.nominal.magnitude, truth[3], rtol=0, atol=ATOL)
    assert_allclose(fit.covariance(), (gain * s) @ (gain * s).T, rtol=0, atol=2e-12)
    assert_allclose(fit.residuals.nominal.magnitude, residuals, rtol=0, atol=ATOL)
    assert_allclose(
        fit.residuals.covariance(fit.residuals).magnitude,
        (projection * s) @ (projection * s).T,
        atol=2e-12,
        rtol=0,
    )
    if weighting == "equal":
        assert fit.chi_square is None
    else:
        assert_allclose(fit.chi_square, residuals @ w @ residuals, rtol=0, atol=1e-8)


def test_reviewed_origin_and_no_drift(traverse):
    obs = traverse()
    trial = obs.reject(obs.ids[0], reason="settling")
    fit = fit_relative_loop(trial, drift="linear", reference="A")
    assert fit.table.id.tolist() == list(trial.accepted)
    assert fit.table.elapsed_h.tolist() == [1, 2, 3, 4, 5]
    assert_allclose(fit.zero.nominal.magnitude, 102000.0, atol=ATOL, rtol=0)

    fixed = fit_relative_loop(obs, drift="none")
    assert fixed.drift_rate is None
    assert_array_equal(
        fixed.covariance(), fixed.indications.covariance(fixed.indications).magnitude
    )
    assert_allclose(
        fixed.indications.nominal.magnitude, [102005, 102022, 101982], rtol=0, atol=ATOL
    )
    assert_allclose(
        fixed.residuals.nominal.magnitude, [-5, -3, -1, 1, 3, 5], rtol=0, atol=ATOL
    )


def test_rank_and_input_diagnostics(traverse):
    for obs in (traverse("ABC"), traverse(hours=[0] * 6)):
        with pytest.raises(LoopRankError) as info:
            fit_relative_loop(obs, drift="linear")
        assert (info.value.rank, info.value.columns) == (3, 4)
    with pytest.raises(ValueError, match="use_drift"):
        fit_relative_loop(traverse(header=True), drift="linear")
    unknown = traverse(errors=None)
    with pytest.raises(ValueError, match="standard uncertainties"):
        fit_relative_loop(unknown, drift="linear")
    fit = fit_relative_loop(unknown, drift="linear", weighting="equal")
    with pytest.raises(ValueError, match="Unknown covariance"):
        fit.covariance()
    obs = traverse()
    for options in (
        dict(drift="bad"),
        dict(drift="none", weighting="bad"),
        dict(drift="linear", reference="D"),
    ):
        with pytest.raises(ValueError):
            fit_relative_loop(obs, **options)
    with pytest.raises(ValueError, match="No accepted"):
        fit_relative_loop(obs.reject(obs.ids, reason="meter off"), drift="none")


def test_geometry_and_signed_transfer(traverse):
    obs = traverse("ABA")
    heights = {1: 20 * u.cm, 2: 0.3 * u.m, 3: 0.4 * u.m}
    params = dict(heights=heights, height_datum="bolt", drift="linear")
    with pytest.raises(ValueError, match="Unequal"):
        fit_relative_loop(obs, **params)
    profiles = {
        p: VerticalGravityProfile(
            (12.0, -300.0), station=p, height_datum="bolt", height_range=(0.0, 1.0)
        )
        for p in "AB"
    }
    fit = fit_relative_loop(obs, profiles=profiles, height=30 * u.cm, **params)
    assert_allclose(fit.table.transfer_ugal, [-30.0, 0.0, 30.0], rtol=0, atol=1e-12)
    assert_allclose(fit.drift_rate.nominal.magnitude, 32.0, rtol=0, atol=ATOL)
    assert_allclose(fit.gravity.nominal.magnitude, [0, 17], rtol=0, atol=ATOL)
    assert "transfer_ugal" not in obs.table
    for change in (
        dict(heights=None),
        dict(heights={}),
        dict(height=1.1 * u.m),
        dict(profiles={}),
        dict(height_datum="floor"),
        dict(height=None),
    ):
        with pytest.raises(ValueError):
            fit_relative_loop(
                obs, **(params | dict(profiles=profiles, height=0.3 * u.m) | change)
            )


def test_reject_conflicting_height_basis(export_file):
    export = export_file(
        [("A", 1, 1), ("B", 2, 2)], corrections={"c_height": (1.0, {})}
    )
    obs = export.native.observations(
        loop="L", utc_offset=0 * u.h, uncertainty=1 * u.uGal
    )
    with pytest.raises(ValueError, match="assignments"):
        fit_relative_loop(obs, drift="none")
    with pytest.raises(ValueError, match="already active"):
        fit_relative_loop(
            obs.assign(reason="log"),
            drift="none",
            heights={1: 0.5 * u.m, 2: 0.5 * u.m},
            height_datum="bolt",
        )
