"""Check the adjustment quantities against small systems with known solutions."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from gmeterpy.analysis import AdjustmentResults
from gmeterpy.analysis.dmatrices import dmvstack
from gmeterpy.core import Network
from gmeterpy.survey import GravityValues, Ties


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


def test_supplied_equations_preserve_the_model_options():
    class ExternalModel:
        def dmatrices(self, *, scale):
            return (
                pd.DataFrame({"A": [1.0, 1.0]}),
                np.diag([1.0, 3.0]),
                np.array([[1.0], [3.0]]) * scale,
            )

    solution = Network().add_data(ExternalModel(), scale=2.0).adjust()

    # The weighted mean of 2 and 6 with weights 1 and 3 is 5.
    assert solution.params["A"] == pytest.approx(5.0)
