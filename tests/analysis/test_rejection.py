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
