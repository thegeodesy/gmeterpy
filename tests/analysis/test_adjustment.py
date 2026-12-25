"""Check the adjustment quantities against small systems with known solutions."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from gmeterpy.analysis import AdjustmentResults, lstsqadj, lstsqadj_free_datum
from gmeterpy.analysis.dmatrices import dmvstack
from gmeterpy.core import GravityValues, Network, Ties


@pytest.mark.parametrize("array", [np.asarray, np.asmatrix])
def test_adjust_column_observations(array):
    design = array([[1.0], [1.0], [1.0]])
    observations = array([[1.0], [2.0], [3.0]])

    x, rs, rank, residuals, s0, covariance = lstsqadj(design, observations)

    np.testing.assert_allclose(x, [[2]])
    assert rs.size == 0
    assert rank == 1
    np.testing.assert_allclose(residuals, [[1], [0], [-1]], atol=1e-14)
    assert isinstance(s0, float)
    assert s0 == pytest.approx(1)
    np.testing.assert_allclose(covariance, [[1 / 3]])


@pytest.mark.parametrize("array", [np.asarray, np.asmatrix])
def test_free_datum_column_observations(array):
    design = array([[-1.0, 1.0]] * 3)
    observations = array([[1.0], [2.0], [3.0]])
    datum = array([[1.0], [1.0]])

    x, rs, rank, residuals, s0, covariance = lstsqadj_free_datum(
        design, observations, datum
    )

    np.testing.assert_allclose(x, [[-1], [1]])
    assert rs.size == 0
    assert rank == 2
    np.testing.assert_allclose(residuals, [[1], [0], [-1]], atol=1e-14)
    assert isinstance(s0, float)
    assert s0 == pytest.approx(1)
    np.testing.assert_allclose(covariance, np.array([[1, -1], [-1, 1]]) / 12)


def test_adjust_correlated_observations():
    # The full weight matrix gives row sums 3, 3, 1 and a weighted mean 12/7.
    weights = np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    observations = np.array([1.0, 2.0, 3.0])

    x, _, _, residuals, s0, covariance = lstsqadj(
        np.ones((3, 1)), observations, weights
    )

    np.testing.assert_allclose(x, [12 / 7])
    np.testing.assert_allclose(residuals, np.array([5, -2, -9]) / 7)
    assert s0**2 == pytest.approx(17 / 14)
    np.testing.assert_allclose(covariance, [[17 / 98]])


def test_free_datum_with_flat_observations_and_matrix_weights():
    design = np.array([[-1.0, 1.0]] * 3)
    weights = np.asmatrix(np.diag([1.0, 1.0, 2.0]))

    x, _, _, residuals, s0, covariance = lstsqadj_free_datum(
        design, np.array([1, 2, 3]), np.ones(2), weights
    )

    np.testing.assert_allclose(x, [-1.125, 1.125])
    np.testing.assert_allclose(residuals, [1.25, 0.25, -0.75])
    assert s0**2 == pytest.approx(11 / 8)
    np.testing.assert_allclose(covariance, 11 / 128 * np.array([[1, -1], [-1, 1]]))


def test_adjustment_requires_one_observation_per_row_and_residual_freedom():
    design = np.ones((3, 1))

    with pytest.raises(ValueError, match="one observation"):
        lstsqadj(design, np.ones((3, 2)))
    with pytest.raises(ValueError, match="weight matrix"):
        lstsqadj(design, np.ones(3), np.ones(3))
    with pytest.raises(ValueError, match="degrees of freedom"):
        lstsqadj(np.eye(2), np.ones(2))
    with pytest.raises(ValueError, match="degrees of freedom"):
        lstsqadj_free_datum(np.array([[-1, 1]]), np.ones(1), np.ones(2))
    with pytest.raises(ValueError, match="datum vector"):
        lstsqadj_free_datum(np.array([[-1, 1]] * 3), np.ones(3), np.ones(3))


def test_stack_preserves_observation_order_and_independent_weight_blocks():
    first = pd.DataFrame({"C": [1.0, 2.0], "A": [3.0, 4.0]}, index=[5, 2])
    second = pd.DataFrame({"B": [5.0], "A": [6.0]}, index=[5])
    weights = np.array([[2.0, 0.5], [0.5, 3.0]])

    design, weight, observed = dmvstack(
        first, weights, [[10], [20]], second, [[4.0]], [[30]]
    )

    expected = pd.DataFrame(
        {"A": [3.0, 4.0, 6.0], "B": [0.0, 0.0, 5.0], "C": [1.0, 2.0, 0.0]},
        index=[5, 2, 5],
    )
    pd.testing.assert_frame_equal(design, expected)
    np.testing.assert_array_equal(weight, [[2, 0.5, 0], [0.5, 3, 0], [0, 0, 4]])
    np.testing.assert_array_equal(observed, [[10], [20], [30]])


def test_network_combines_gravity_values_and_ties():
    values = GravityValues(pd.DataFrame({"name": ["B", "A"], "g": [102.0, 100.0]}))
    ties = Ties(
        pd.DataFrame(
            {
                "from": ["A", "A", "B"],
                "to": "C",
                "date": "2025-01-01",
                "meter_sn": "CG5",
                "operator": "survey",
                "delta_g": [4.0, 6.0, 3.0],
                "stdev": 1.0,
            }
        )
    )

    network = Network().add_data(values).add_data(ties)
    result = network.adjust()

    assert list(result.params.index) == ["A", "B", "C"]
    np.testing.assert_allclose(result.params, [100, 102, 105])
    assert result.degrees_of_freedom == 2
    assert result.s0 == pytest.approx(1)


@pytest.mark.parametrize("confidence", [0.95, 0.90])
def test_chi2_uses_the_central_interval_and_squared_scale(confidence):
    model = sm.OLS([1.0, 2.0, 3.0], np.ones((3, 1)))
    result = AdjustmentResults(model, model.fit())

    statistic, lower, upper = result.chi2(alpha=confidence, scale=2.0)

    # With two degrees of freedom the survival function is exp(-x / 2).
    tail = (1 - confidence) / 2
    assert statistic == pytest.approx(0.5)
    assert lower == pytest.approx(-2 * np.log(1 - tail))
    assert upper == pytest.approx(-2 * np.log(tail))
