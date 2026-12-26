"""Sample selection and fitting for a single free-fall trajectory."""

import numpy as np
import pytest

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
