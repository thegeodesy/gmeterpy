"""Check vectors of differences, including two shared sources of dependence."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from thegeodesy import u

from gmeterpy.analysis import fit_relative_loop


def test_directed_ties_and_shared_point(traverse):
    obs = traverse()
    fit = fit_relative_loop(obs, drift="linear", reference="B")
    ties = fit.ties()
    assert ties.pairs == (("A", "B"), ("B", "C"))
    assert ties.reading_ids == obs.ids
    assert_allclose(ties.gravity.nominal.magnitude, [17, -40], rtol=0, atol=2e-9)
    assert_allclose(ties.table.std_ugal, 2.0, rtol=1e-13)
    # Symmetric visits cancel drift. The two differences have B
    # with opposite signs, contributing minus its mean variance.
    assert_allclose(
        ties.covariance().m_as(u.uGal**2), [[4, -2], [-2, 4]], rtol=0, atol=1e-13
    )
    assert_allclose(ties.correlation(), [[1, -0.5], [-0.5, 1]], atol=1e-13)
    both = fit.ties([("A", "B"), ("B", "A")])
    assert_allclose(both.gravity.nominal.magnitude, [17, -17], rtol=0, atol=2e-9)
    assert_allclose(both.covariance().magnitude, [[4, -4], [-4, 4]], rtol=0, atol=1e-13)
    assert (both.gravity[0] + both.gravity[1]).uncertainty.std.magnitude == 0
    with pytest.raises(KeyError):
        fit.ties([("A", "Z")])
    for pairs in [[], [("A", "A")], [("A", "C")] * 2]:
        with pytest.raises(ValueError):
            fit.ties(pairs)


def test_single_raw_return_is_a_check_only_without_free_rate(traverse):
    # The two measured legs are +10 and -8 µGal.
    obs = traverse("ABA", noise=[0, -9, -2], errors=1 * u.uGal)
    fixed = fit_relative_loop(obs, drift="none")
    repeated = fixed.closures()
    assert repeated.table.point.tolist() == ["A"]
    assert_allclose(repeated.raw_returns.nominal.magnitude, [2], atol=2e-9)
    assert_allclose(repeated.gravity.nominal.magnitude, [2], atol=2e-9)
    assert_allclose(repeated.covariance().magnitude, [[2.0]])
    assert_array_equal(repeated.contrasts, [[1.0]])

    free = fit_relative_loop(obs, drift="linear").closures()
    assert free.gravity is None
    assert free.contrasts.shape == (0, 1)
    assert free.covariance().shape == (0, 0)
    assert_allclose(free.returns.nominal.magnitude, 0.0, atol=2e-9)
    assert_allclose(free.returns.uncertainty.std.magnitude, 0.0, atol=1e-13)


def test_fitted_drift_and_return_means_share_errors(traverse):
    # A-B-C-B-A, returns separated by four and two hours.
    obs = traverse("ABCBA", noise=[0, 0, 0, 2, 0], errors=1 * u.uGal)
    fit = fit_relative_loop(obs, drift="linear")
    check = fit.closures()
    assert check.table.start_setup.tolist() == [1, 2]
    assert check.table.end_setup.tolist() == [5, 4]
    assert_allclose(check.table.elapsed_h, [4.0, 2.0])
    assert_allclose(check.raw_returns.nominal.magnitude, [8.0, 6.0], rtol=0, atol=2e-9)
    assert_allclose(check.returns.nominal.magnitude, [-0.8, 1.6], rtol=0, atol=2e-9)
    assert_allclose(
        check.returns.covariance(check.returns).magnitude,
        [[0.4, -0.8], [-0.8, 1.6]],
        rtol=0,
        atol=1e-13,
    )
    assert_array_equal(check.contrasts, [[-0.5, 1.0]])
    assert_allclose(check.gravity.nominal.magnitude, [2.0], atol=2e-9)
    assert_allclose(check.covariance().magnitude, [[2.5]], atol=1e-13)
    assert_allclose(
        check.contrasts @ check.returns.nominal.magnitude,
        check.gravity.nominal.magnitude,
        atol=1e-13,
    )


def test_multiple_visits_share_first_setup_and_missing_intermediate(traverse):
    obs = traverse("ABABA", errors=1 * u.uGal)
    check = fit_relative_loop(obs, drift="none").closures()
    assert check.table.point.tolist() == ["A", "A", "B"]
    # Allow the rounding from converting mGal to µGal before propagation.
    assert_allclose(
        check.covariance().magnitude,
        [[2, 1, 0], [1, 2, 0], [0, 0, 2]],
        rtol=0,
        atol=4e-15,
    )
    omitted = obs.reject(obs.ids[2], reason="movement")
    revised = fit_relative_loop(omitted, drift="linear").closures()
    assert revised.table.end_setup.tolist() == [5, 4]
    assert revised.fit.observations.summary().accepted.tolist() == [1, 1, 0, 1, 1]
    assert_allclose(revised.gravity.uncertainty.std.magnitude, np.sqrt(2.5), rtol=1e-13)


def test_weighted_times_unknown_errors_and_no_return(traverse):
    obs = traverse("AABBA", errors=np.array([1.0, 2.0, 1.0, 1.0, 2.0]) * u.uGal)
    check = fit_relative_loop(obs, drift="none").closures()
    assert_allclose(check.table.elapsed_h, [3.8], rtol=1e-13)
    assert_allclose(check.table.raw_ugal, [7.6], rtol=0, atol=2e-9)
    assert_allclose(check.covariance().magnitude, [[4.8]], rtol=1e-13)

    no_returns = fit_relative_loop(traverse("ABC"), drift="none").closures()
    assert no_returns.table.empty
    assert no_returns.raw_returns is no_returns.returns is no_returns.gravity is None
    assert no_returns.covariance().shape == (0, 0)

    unknown = fit_relative_loop(
        traverse("ABA", errors=None), drift="none", weighting="equal"
    )
    assert unknown.ties().table.std_ugal.isna().all()
    assert unknown.closures().table.raw_std_ugal.isna().all()
    assert_array_equal(
        unknown.closures().covariance(known_only=True).magnitude, [[0.0]]
    )
    with pytest.raises(ValueError, match="Unknown covariance"):
        unknown.closures().covariance()


def test_height_endpoints_and_same_point_reinstallation(traverse):
    obs = traverse("AABB").assign(starts=[], reason="Two points")
    fit = fit_relative_loop(
        obs, drift="linear", heights={1: 20 * u.cm, 2: 30 * u.cm}, height_datum="bolt"
    )
    reverse = fit.ties([("B", "A")]).table.iloc[0]
    assert (reverse.start_m, reverse.end_m) == (0.3, 0.2)
    split = obs.assign(starts=[obs.ids[1]], reason="New setup at A")
    assert fit_relative_loop(
        split, drift="none"
    ).closures().table.end_setup.tolist() == [2]


def test_equal_epochs_with_different_counts_still_check_closure(traverse):
    obs = traverse(
        "BBAAAA",
        hours=[0.0, 0.5, *([62 / 60] * 4)],
        noise=[0, 0, 0, 0, 0, 10],
        errors=1 * u.uGal,
    )
    split = obs.assign(
        starts=[obs.ids[-1]], reason="Separate installation with same clock label"
    )
    check = fit_relative_loop(split, drift="linear").closures()
    assert check.table.elapsed_h.tolist() == [0.0]
    assert_allclose(check.gravity.nominal.magnitude, [10.0], rtol=0, atol=2e-9)
    assert_allclose(check.covariance().magnitude, [[4 / 3]], rtol=1e-13)
