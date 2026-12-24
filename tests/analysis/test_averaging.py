"""Check weighting and uncertainty estimation independently."""

import numpy as np
import pytest

from gmeterpy.analysis import arithmetic_mean, weighted_mean


def test_weighted_mean_uses_relative_precision_and_external_scatter():
    # Weights 1 and 1/4 give a mean of 2 and weighted residual sum of 20.
    assert weighted_mean([0, 10], [1, 2]) == pytest.approx((2, 4))
    assert weighted_mean([0, 10], [10, 20]) == pytest.approx((2, 4))


def test_arithmetic_mean_propagates_independent_uncertainties():
    assert arithmetic_mean([1, 4, 7], [1, 2, 2]) == pytest.approx((4, 1))


@pytest.mark.parametrize("average", [weighted_mean, arithmetic_mean])
def test_equal_weights_agree_for_each_uncertainty_method(average):
    # The sample standard deviation is 3. Each supplied uncertainty is 1.
    x = np.array([1.0, 4.0, 7.0])
    u = np.ones(3)
    assert average(x, u, method="external") == pytest.approx((4, np.sqrt(3)))
    assert average(x, u, method="propagated") == pytest.approx((4, 1 / np.sqrt(3)))


def test_coincident_observations_have_zero_scatter():
    assert weighted_mean([10, 10], [1, 2]) == (10, 0)
    assert weighted_mean([10, 10], [1, 2], method="propagated") == pytest.approx(
        (10, 2 / np.sqrt(5))
    )


@pytest.mark.parametrize("average", [weighted_mean, arithmetic_mean])
@pytest.mark.parametrize("method", ["external", "propagated"])
def test_single_observation_keeps_its_uncertainty(average, method):
    assert average([7], [2], method=method) == (7, 2)


@pytest.mark.parametrize("average", [weighted_mean, arithmetic_mean])
def test_invalid_inputs(average):
    with pytest.raises(ValueError, match="nonempty"):
        average([], [])
    with pytest.raises(ValueError, match="equal length"):
        average([1, 2], [1])
    with pytest.raises(ValueError, match="1-D"):
        average([[1, 2]], [[1, 1]])
    with pytest.raises(ValueError, match="method"):
        average([1], [1], method="unknown")
