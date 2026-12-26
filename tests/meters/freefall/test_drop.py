"""Sample selection and fitting for a single free-fall trajectory."""

import numpy as np
import pytest
from matplotlib.figure import Figure

from gmeterpy.meters.freefall import FreeFallDrop


def trajectory():
    # Unequal crossing intervals expose a second application of the start index.
    time = np.array([0, 24, 45, 64, 82, 99, 115, 130, 144, 157]) / 1000
    distance = 0.45 * time + 0.5 * 9.81 * time**2
    return time, distance


@pytest.mark.parametrize("model", ["ols", "WLS", "", None])
def test_unsupported_model(model):
    drop = FreeFallDrop(*trajectory())

    with pytest.raises(ValueError, match=r"OLS.*RLM"):
        drop.fit(model=model)


@pytest.mark.parametrize("before, after", [(0, 0), (0, 3), (1, 1), (6, 0), (4, 2)])
def test_truncated_trajectory_uses_first_retained_crossing(before, after):
    time, distance = trajectory()
    stop = len(time) - after
    drop = FreeFallDrop(time.copy(), distance.copy())

    trimmed = drop.truncate(before, after)
    fit = trimmed.fit()

    assert trimmed is drop
    np.testing.assert_array_equal(drop.time, time[before:stop] - time[before])
    np.testing.assert_array_equal(drop.distance, distance[before:stop])
    assert fit.results["drop_duration"] == time[stop - 1] - time[before]
    assert fit.results["z0"] == pytest.approx(distance[before], abs=1e-12)
    assert fit.results["v0"] == pytest.approx(0.45 + 9.81 * time[before], abs=1e-11)
    assert fit.results["g0"] == pytest.approx(981_000_000, rel=0, abs=0.005)
    assert np.isfinite(fit.results["err"])


@pytest.mark.parametrize(
    "before, after", [(-1, 0), (0, -1), (1.5, 0), (0, True), (10, 0), (4, 7)]
)
def test_invalid_truncation_preserves_trajectory(before, after):
    time, distance = trajectory()
    drop = FreeFallDrop(time.copy(), distance.copy())

    with pytest.raises(ValueError, match="sample"):
        drop.truncate(before, after)

    np.testing.assert_array_equal(drop.time, time)
    np.testing.assert_array_equal(drop.distance, distance)


@pytest.mark.parametrize("model", ["OLS", "RLM"])
def test_fit_requires_a_residual_degree_of_freedom(model):
    time, distance = trajectory()
    drop = FreeFallDrop(time[:3], distance[:3])

    with pytest.raises(ValueError, match="at least 4 samples"):
        drop.fit(model=model)


def test_plot_residuals_preserves_sign_scale_and_ols_gaps():
    # Each block of four offsets is orthogonal to 1, t and t² on this
    # uniform grid, so OLS must leave the offsets in the residuals.
    time = np.arange(9) * 0.02
    offsets_nm = np.array([1, -3, 3, -1, np.nan, 1, -3, 3, -1])
    distance = 0.45 * time + 0.5 * 9.81 * time**2 + offsets_nm * 1e-9
    fit = FreeFallDrop(time, distance).fit(missing="drop")

    ax = fit.plot_residuals(ax=Figure().subplots())

    (line,) = ax.lines
    np.testing.assert_array_equal(line.get_xdata(), time)
    # Allow 1e-13 m for roundoff in the quadratic fit and subtraction.
    np.testing.assert_allclose(line.get_ydata(), offsets_nm, rtol=0, atol=1e-4)


@pytest.mark.parametrize("model", ["OLS", "RLM"])
def test_plot_residuals_uses_retained_times_and_unweighted_distances(model):
    time, distance = trajectory()
    distance += 1e-9 * np.array([0, 1, -1, 3, -5, 100, 2, 4, 1, -2])
    fit = FreeFallDrop(time, distance).truncate(1, 1).fit(model=model)
    expected_time = time[1:-1] - time[1]
    expected_nm = (distance[1:-1] - fit.stats_results.fittedvalues) * 1e9
    residuals = fit.stats_results.resid.copy()
    if model == "RLM":
        assert fit.stats_results.weights[4] == 0

    figure = Figure()
    left, right = figure.subplots(1, 2)
    (reference,) = right.plot([0, 1], [2, 3])

    assert fit.plot_residuals(ax=left) is left
    assert fit.plot_residuals(ax=left) is left

    assert figure.axes == [left, right]
    assert list(right.lines) == [reference]
    assert left.get_xlabel() == "Elapsed time (s)"
    assert left.get_ylabel() == "Distance residual (nm)"
    assert len(left.lines) == 2
    for line in left.lines:
        np.testing.assert_array_equal(line.get_xdata(), expected_time)
        np.testing.assert_array_equal(line.get_ydata(), expected_nm)
    np.testing.assert_array_equal(fit.model.time, expected_time)
    np.testing.assert_array_equal(fit.stats_results.resid, residuals)


def test_plot_residuals_rejects_trajectory_trimmed_after_fit():
    drop = FreeFallDrop(*trajectory())
    fit = drop.fit()
    drop.truncate(before=1)
    ax = Figure().subplots()

    with pytest.raises(ValueError, match="fitted crossings"):
        fit.plot_residuals(ax=ax)

    assert not ax.lines
