"""Independent scalar and matrix checks for source-based propagation."""

from copy import deepcopy

import numpy as np
import pytest
from astropy import units as u

from gmeterpy import Quantity
from gmeterpy.uncertainty import UncertaintyBudget


def test_stack_preserves_signed_columns_units_and_order():
    original = Quantity([1.0, 2.0, 3.0] * u.cm, uncertainty=[1.0, 2.0, 3.0])
    selected = Quantity.stack([original[2], -original[0].to(u.mm), original[2]])
    np.testing.assert_array_equal(selected.nominal.value, [3, -1, 3])
    np.testing.assert_array_equal(
        selected.covariance(original).to_value(u.cm**2),
        [[0, 0, 9], [-1, 0, 0], [0, 0, 9]],
    )
    independent = Quantity(1 * u.cm, uncertainty=1)
    mixed = Quantity.stack([original[0], independent, Quantity.exact(1 * u.cm)])
    np.testing.assert_array_equal(mixed.covariance(mixed).value, np.diag([1, 1, 0]))
    assert Quantity.stack([independent]).nominal.shape == (1,)


def test_stack_retains_unknown_effects_and_validates_dimensions():
    common = Quantity(0 * u.m, name="unknown")
    pair = Quantity.stack([common, common + 1 * u.m])
    assert pair.uncertainty.missing == ("unknown",)
    assert (pair[1] - pair[0]).uncertainty.std.value == 0

    for invalid in (
        [],
        [common, 1 * u.m],
        [Quantity([1] * u.m)],
        [common, Quantity(1 * u.s)],
    ):
        with pytest.raises((TypeError, ValueError)):
            Quantity.stack(invalid)


def test_common_offset_survives_mean_and_cancels_from_difference():
    observations = Quantity([426.5, 427.5] * u.mm, uncertainty=0.8, name="reading")
    offset = Quantity(-2.5 * u.cm, uncertainty=0.6 * u.mm, name="scale")
    corrected = observations + offset
    difference = corrected[1] - corrected[0]

    assert isinstance(difference.uncertainty, UncertaintyBudget)
    assert difference.nominal == 1 * u.mm
    assert difference.uncertainty.std.value == pytest.approx(np.sqrt(1.28))
    assert corrected.mean().nominal == 402 * u.mm
    assert corrected.mean().uncertainty.std.value == pytest.approx(np.sqrt(0.68))
    np.testing.assert_allclose(
        corrected.covariance(corrected).value,
        [[1, 0.36], [0.36, 1]],
        atol=1e-15,
        rtol=0,
    )
    assert (deepcopy(corrected) - corrected).mean().uncertainty.std == 0 * u.mm
    independent = Quantity(-2.5 * u.cm, uncertainty=0.6 * u.mm, name="scale")
    assert (offset - independent).to(u.mm).uncertainty.std.value == pytest.approx(
        np.sqrt(0.72)
    )


def test_missing_uncertainty_is_not_exact_or_common_by_name():
    x = Quantity([1.0, 2.0], name="readings")
    a, b = x[0] + x[1], x[0] - x[1]
    with pytest.raises(ValueError, match="Unknown covariance"):
        a.covariance(b)
    with pytest.raises(ValueError, match="readings"):
        _ = x.mean().uncertainty.std
    assert x[0].covariance(x[1]).value == 0
    assert (x[0] - x[0]).uncertainty.std.value == 0
    assert (x[0] - Quantity(1, name="readings")).uncertainty.missing == (
        "readings",
        "readings",
    )
    assert Quantity.exact(1).uncertainty.std.value == 0
    assert (a * 0).uncertainty.missing == ()
    assert a.uncertainty.table().missing.item()


def test_products_ratios_and_astropy_operands_follow_signed_derivatives():
    x = Quantity(2 * u.m, uncertainty=1 * u.cm)
    y = Quantity(4 * u.s, uncertainty=0.5)
    rate = x / y
    np.testing.assert_allclose(
        rate.uncertainty.table().signed, [0.0025, -0.0625], rtol=0, atol=1e-16
    )
    assert (rate * y - x).uncertainty.std.value == pytest.approx(0, abs=1e-16)
    assert (2 * u.m - x).uncertainty.table().signed.item() == -0.01
    assert (2 * u.s / y).uncertainty.table().signed.item() == -0.0625
    assert (2 * x).uncertainty.std == 0.02 * u.m
    assert (1 - x / x).uncertainty.std.value == 0
    assert (x * u.s).uncertainty.std == 0.01 * u.m * u.s
    assert (x + 2 * u.cm).nominal == 2.02 * u.m
    assert (x * x).uncertainty.std.value == pytest.approx(0.04)
    with pytest.raises(ZeroDivisionError):
        _ = x / 0


def test_correlated_vector_selection_and_unit_conversion():
    covariance = np.array([[1.0, -0.5], [-0.5, 4.0]])
    values = np.array([2.0, 4.0]) * u.cm
    x = Quantity(values, covariance=covariance * u.mm**2)
    values[:] = 0 * u.cm
    x.nominal[:] = 0 * u.cm
    shuffled = x[[1, 0, 1]].to(u.mm)
    np.testing.assert_array_equal(shuffled.nominal.value, [40, 20, 40])
    np.testing.assert_allclose(
        shuffled.covariance(x).to_value(u.mm**2),
        covariance[[1, 0, 1]],
        rtol=0,
        atol=2e-15,
    )
    with pytest.raises(ValueError, match="scalar"):
        shuffled.uncertainty.table()

    shared = Quantity([1.0], uncertainty=2)
    assert (shared * np.ones(5)).mean().uncertainty.std.value == pytest.approx(2)
    with pytest.raises(ValueError, match="nonempty"):
        _ = x[:0]


@pytest.mark.parametrize(
    "kw",
    [
        {"uncertainty": -0.1},
        {"uncertainty": np.inf},
        {"uncertainty": 1, "covariance": np.eye(2)},
        {"covariance": [1, 1]},
        {"covariance": [[1, 2], [2, 1]]},
        {"covariance": [[1, 2], [0, 1]]},
        {"name": "  "},
        {"uncertainty": 1 * u.s},
    ],
)
def test_invalid_uncertainty_specifications(kw):
    with pytest.raises(ValueError):
        Quantity([0.0, 1.0] * u.m, **kw)


def test_signed_responses_are_detached_through_fitting():
    from scipy import sparse

    from gmeterpy.uncertainty import Source, propagate

    scale = Source("calibration", True)
    datum = Source("origin", False)
    columns = sparse.csr_matrix([[1.0, 2.0], [-2.0, 3.0]])
    readings = Quantity.from_responses(
        [10, 15] * u.mm, {scale: columns, datum: [[1], [1]]}
    )

    columns.data[:] = 0
    detached = readings.responses
    detached[scale].data[:] = 0
    detached.clear()
    fitted = readings.with_nominal([1.1, 1.4] * u.cm)
    change = propagate(3 * u.mm, (fitted, [[-1, 0]]), (readings, [[0, 1]]))

    np.testing.assert_array_equal(readings.nominal.to_value(u.mm), [10, 15])
    np.testing.assert_allclose(
        fitted.nominal.to_value(u.mm), [11, 14], atol=1e-14, rtol=0
    )
    assert set(change.responses) == {scale, datum}
    np.testing.assert_array_equal(change.responses[scale].toarray(), [[-3, 1]])
    assert not change.uncertainty.missing
    assert change.covariance(change).to_value(u.mm**2) == 10


def test_invalid_linearizations_fail_even_for_exact_inputs():
    from gmeterpy.uncertainty import Source, propagate

    exact = Quantity.exact(1 * u.m)
    for invalid in ([[1, 2]], [[1], [2]], [[np.nan]], [1]):
        with pytest.raises(ValueError):
            propagate(1 * u.m, (exact, invalid))
    with pytest.raises(TypeError):
        propagate(1 * u.m, (exact, [[1j]]))
    with pytest.raises(ValueError, match="shape"):
        exact.with_nominal([2] * u.m)

    first = Source("first", True)
    renamed = Source("second", True, first.key)
    with pytest.raises(ValueError, match="Duplicate"):
        Quantity.from_responses(0 * u.m, {first: [[1]], renamed: [[2]]})
    with pytest.raises(ValueError, match="identity"):
        Source("first", False, (first.key, "wrong"))


def test_missing_or_malformed_sparse_responses_are_rejected():
    from scipy import sparse

    from gmeterpy.uncertainty import Source, propagate

    masked = np.ma.array([[1.0, 42.0]], mask=[[False, True]])
    broken = sparse.csr_matrix([[1.0, 0.0]])
    broken.indices[0] = 9
    x = Quantity([1, 2] * u.m, uncertainty=1)

    for matrix in (masked, sparse.csr_array([1.0, 2.0]), broken):
        with pytest.raises(ValueError):
            propagate(1 * u.m, (x, matrix))
        with pytest.raises(ValueError):
            Quantity.from_responses(1 * u.m, {Source("error", True): matrix})
