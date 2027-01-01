import numpy as np
import pytest

from gmeterpy.analysis import sigma_clip_mask


@pytest.mark.parametrize(
    ("values", "sigma", "expected"),
    [
        ([0, 2], 1.0, [True, True]),  # Both exactly on the limits.
        ([4, 4, 4], 3.0, [True, True, True]),
        ([10] + [0] * 10 + [100], 2.0, [False] + [True] * 10 + [False]),
    ],
)
def test_sigma_clip_mask(values, sigma, expected):
    observations = np.array(values, dtype=float)
    mask = sigma_clip_mask(observations, sigma=sigma)
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(observations, values)


@pytest.mark.parametrize(
    "baseline,step", [(0.0, 0.03), (981570666.0, 0.05), (2**60, 1)]
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_inclusive_population_limit(baseline, step, sign):
    # With nine identical readings, the tenth is exactly three population
    # standard deviations from the mean for every nonzero difference.
    values = [baseline] * 9 + [baseline + sign * step]
    assert sigma_clip_mask(values).all()
    np.testing.assert_array_equal(
        sigma_clip_mask(values, np.nextafter(3.0, 0.0)), [True] * 9 + [False]
    )


def test_limit_after_removing_outlier():
    values = [0.0] * 9 + [0.03, 200.0]
    np.testing.assert_array_equal(sigma_clip_mask(values), [True] * 10 + [False])


def test_adjacent_observations_on_either_side_of_limit():
    # These offsets have mean zero and population standard deviation six.
    values = 981570666.0 + np.array([-5, -5, -3, -3, -2, 0, 0, 0, 0, 0, 18])
    edge = values[-1]
    assert sigma_clip_mask(values).all()
    values[-1] = np.nextafter(edge, -np.inf)
    assert sigma_clip_mask(values).all()
    values[-1] = np.nextafter(edge, np.inf)
    np.testing.assert_array_equal(sigma_clip_mask(values), [True] * 10 + [False])


def test_excluded_observation_cannot_reenter_when_limits_shift():
    values = [19, 21, 26, 33, 37, 37, 52, 52, 52, 55]
    # The first pass removes 55. Later removal of low values moves the
    # upper limit above 55, but only the remaining sample is screened.
    np.testing.assert_array_equal(
        sigma_clip_mask(values, 1.25), [False] * 4 + [True] * 5 + [False]
    )
