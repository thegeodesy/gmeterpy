import numpy as np
import pytest

from gmeterpy.analysis import grubbs_outlier_test, sigma_clip_mask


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


def test_grubbs_nist_sample():
    # NIST/SEMATECH handbook 1.3.5.17.1 reports G for the maximum.
    # Use the two-sided cutoff here, as either extreme can be flagged.
    values = [199.31, 199.53, 200.19, 200.82, 201.92, 201.95, 202.18, 245.57]

    scores, critical, no_outliers, index = grubbs_outlier_test(values)

    assert index == 7
    assert scores[index] == pytest.approx(2.46876461)
    assert critical == pytest.approx(2.12664509)
    assert no_outliers is False


def test_grubbs_confidence_changes_the_decision():
    observations = np.array([-12.0, -2.0, -1.0, 0.0])

    scores, limit, accepted, index = grubbs_outlier_test(observations)
    _, strict_limit, strict_accepted, strict_index = grubbs_outlier_test(
        observations, alpha=0.99
    )

    # For n = 4, the Student t distribution with two degrees of freedom
    # gives a two-sided critical value of 1.5 * (1 - (1 - confidence) / 4).
    assert limit == pytest.approx(1.48125)
    assert strict_limit == pytest.approx(1.49625)
    assert index == strict_index == 0
    assert limit < scores[index] < strict_limit
    assert accepted is False
    assert strict_accepted is True


def test_grubbs_reports_first_candidate_even_when_sample_is_retained():
    scores, _, no_outliers, index = grubbs_outlier_test([0, 1, 2, 3])

    np.testing.assert_allclose(scores, np.array([1.5, 0.5, 0.5, 1.5]) / np.sqrt(5 / 3))
    assert no_outliers is True
    assert index == 0


@pytest.mark.parametrize(
    "values",
    [
        [1, 2],
        [[1, 2, 3]],
        [1, 1, 1],
        [0.1, 0.1, 0.1],
        [1, 2, np.nan],
        [1, 2, np.inf],
        [1, 2, 3j],
        np.ma.array([1, 2, 3], mask=[False, True, False]),
    ],
)
def test_grubbs_requires_a_finite_sample_with_nonzero_variance(values):
    with pytest.raises(ValueError):
        grubbs_outlier_test(values)


@pytest.mark.parametrize("confidence", [0, 1, -0.1, 1.1, np.nan])
def test_grubbs_invalid_confidence(confidence):
    with pytest.raises(ValueError, match="alpha"):
        grubbs_outlier_test([0, 1, 2, 3], alpha=confidence)
