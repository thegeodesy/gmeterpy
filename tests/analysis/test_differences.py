"""Independent matrix controls for directed changes of absolute gravity."""

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.analysis import AbsoluteOccupation, OccupationDifferences, Occupations


def visits(*observations):
    return Occupations(
        {
            name: AbsoluteOccupation(
                station="A",
                point="bolt",
                instrument="M",
                start="2026-01-01",
                end="2026-01-01",
                height=1 * u.m,
                height_datum="mark",
                tide_system="zero-tide",
                correction_basis="survey",
                gravity=g,
                acquisition_id=name,
                reference="test",
            )
            for name, g in zip("ABC"[: len(observations)], observations, strict=True)
        }
    )


def sample():
    zero = Quantity(0 * u.uGal, uncertainty=2, name="calibration")
    independent = Quantity([10, 12, 8] * u.uGal, uncertainty=[1, 2, 3], name="visits")
    return visits(independent[0] + zero, independent[1] + zero, independent[2] - zero)


def test_signed_differences_and_joint_covariance():
    collection = sample()
    differences = collection.differences()

    assert isinstance(differences, OccupationDifferences)
    assert differences.pairs == (("A", "B"), ("A", "C"), ("B", "C"))
    assert list(differences.table.delta_ugal) == [2, -2, -4]
    assert collection.difference("B", "A").nominal == -2 * u.uGal
    # Independent errors give the diagonal. One signed calibration yields
    # the rank-one term. This control uses small exact binary integers.
    common = [2, 2, -2]
    c = np.diag([1, 4, 9]) + np.outer(common, common)
    design = np.array([[-1, 1, 0], [-1, 0, 1], [0, -1, 1]])
    expected = design @ c @ design.T
    np.testing.assert_array_equal(collection.covariance().m_as(u.uGal**2), c)
    np.testing.assert_array_equal(differences.covariance().m_as(u.uGal**2), expected)
    assert np.linalg.matrix_rank(expected) == 2
    np.testing.assert_array_equal(
        differences.table.std_ugal, np.sqrt(np.diag(expected))
    )
    std = np.sqrt(np.diag(c))
    np.testing.assert_allclose(
        collection.correlation(), c / np.outer(std, std), atol=2e-16, rtol=0
    )

    selected = collection.differences([("C", "B"), ("A", "B")])
    reduced = np.array([[0, 1, -1], [-1, 1, 0]])
    np.testing.assert_array_equal(
        selected.covariance().magnitude, reduced @ c @ reduced.T
    )
    assert selected.table.start.tolist() == ["C", "A"]
    assert collection.differences([("B", "C")]).gravity.nominal.shape == (1,)


def test_scalar_magnitudes_stay_numeric_in_occupation_tables():
    collection = sample()

    visits = collection.table
    pairs = collection.differences().table

    for table, columns in [
        (visits, ["height_m", "gravity_ugal", "statistical_error_ugal"]),
        (pairs, ["delta_ugal", "known_std_ugal", "std_ugal"]),
    ]:
        assert np.issubdtype(table[columns].to_numpy().dtype, np.floating)


def test_source_table_distinguishes_shared_columns_and_opposite_signs():
    collection = sample()
    ab = collection.source_table("A", "B").set_index("source")
    ac = collection.source_table("A", "C").set_index("source")

    assert ab.loc["calibration", "cancels"]
    assert not ab.loc["visits", "shared"]
    assert ab.loc["visits", "covariance_ugal2"] == 0
    assert ac.loc["calibration", "shared"]
    assert ac.loc["calibration", "covariance_ugal2"] == -4
    assert ac.loc["calibration", "signed_ugal"] == -4
    assert not ac.loc["calibration", "cancels"]
    np.testing.assert_allclose((ac.std_ugal**2).sum(), 26, rtol=1e-15, atol=0)

    a, b = [Quantity(i * u.uGal, uncertainty=1, name="same") for i in (1, 2)]
    unrelated = visits(a, b)
    sources = unrelated.source_table("A", "B")
    assert sources.source_id.is_unique and sources.source.tolist() == ["same", "same"]
    assert not sources.shared.any()
    assert unrelated.covariance().magnitude[0, 1] == 0


def test_unknowns_can_cancel_and_partial_covariance_is_explicit():
    zero = Quantity(0 * u.uGal, name="unknown")
    a = Quantity(10 * u.uGal, uncertainty=1)
    b = Quantity(12 * u.uGal, uncertainty=2)
    collection = visits(a + zero, b + zero)
    with pytest.raises(ValueError, match="Unknown covariance"):
        collection.covariance()
    with pytest.raises(ValueError):
        collection.correlation()
    with pytest.raises(TypeError):
        collection.covariance(known_only="no")
    np.testing.assert_array_equal(
        collection.covariance(known_only=True).magnitude, np.diag([1, 4])
    )
    np.testing.assert_array_equal(
        collection.differences().covariance().magnitude, [[5]]
    )
    row = collection.source_table("A", "B").set_index("source").loc["unknown"]
    assert row.cancels and not row.missing and row.std_ugal == 0
    assert np.isnan(row.covariance_ugal2)

    partial = visits(a + zero, b).differences()
    assert partial.table.missing.iloc[0] == ("unknown",)
    assert np.isnan(partial.table.std_ugal.iloc[0])
    assert partial.covariance(known_only=True).magnitude.item() == 5
    with pytest.raises(ValueError):
        partial.covariance()


def test_exact_observations_and_invalid_requests():
    one = Quantity.exact(1 * u.uGal)
    pair = visits(one, one)
    assert pair.source_table("A", "B").empty
    assert np.isnan(pair.correlation()).all()
    assert np.isnan(pair.differences().correlation()).all()
    with pytest.raises(KeyError):
        pair.difference("A", "C")
    with pytest.raises(TypeError, match="Occupations"):
        OccupationDifferences(dict(pair))
    with pytest.raises(ValueError, match="string"):
        pair.difference(["A"], "B")
    with pytest.raises(ValueError):
        visits(one).differences()
    for pairs in ([], [("A", "A")], [("A",)], ["AB"], [("B", "A"), ("B", "A")]):
        with pytest.raises(ValueError):
            pair.differences(pairs)


@pytest.mark.parametrize("reference", ["A", "B", "C", None])
def test_common_gravity_against_independent_gls(reference):
    collection = sample()
    fit = collection.consistency(reference=reference)
    y = np.array([10.0, 12.0, 8.0])
    calibration = np.array([2.0, 2.0, -2.0])
    covariance = np.diag([1.0, 4.0, 9.0]) + np.outer(calibration, calibration)
    one = np.ones(3)
    precision = np.linalg.solve(covariance, one)
    variance = 1 / (one @ precision)
    weights = precision * variance
    estimate = weights @ y
    residuals = y - estimate
    cost = residuals @ np.linalg.solve(covariance, residuals)

    # Unit-scale linear systems with different elimination orders.
    assert fit.dof == 2
    assert fit.chi_square == pytest.approx(cost, rel=1e-14)
    assert sum(x * x for x in fit.whitened) == pytest.approx(cost, rel=1e-14)
    assert fit.p_value == pytest.approx(np.exp(-cost / 2), rel=1e-14)
    assert fit.gravity.nominal.magnitude == pytest.approx(estimate, rel=1e-14)
    assert fit.gravity.uncertainty.std.magnitude**2 == pytest.approx(
        variance, rel=1e-14
    )
    np.testing.assert_allclose(fit.table.weight, weights, atol=2e-15, rtol=0)
    np.testing.assert_allclose(fit.table.residual_ugal, residuals, atol=5e-15, rtol=0)
    np.testing.assert_allclose(
        fit.residuals.covariance(fit.residuals).magnitude,
        covariance - variance,
        atol=1e-14,
        rtol=0,
    )
    table = fit.table
    table.loc["A", "weight"] = 99
    assert fit.table.loc["A", "weight"] != 99


def test_unknown_common_offset_cancels_only_from_consistency_test():
    a, b = [Quantity(g * u.uGal, uncertainty=1) for g in (10, 13)]
    zero = Quantity(0 * u.uGal, name="missing zero")
    fit = visits(a + zero, b + zero).consistency()
    assert fit.gravity.uncertainty.missing == ("missing zero",)
    assert fit.residuals.uncertainty.missing == ()
    assert fit.chi_square == pytest.approx(4.5)
    assert fit.dof == 1
    with pytest.raises(ValueError, match="missing zero"):
        visits(a + zero, b).consistency()


def test_exact_observation_no_artificial_standardized_residual():
    group = visits(
        Quantity(1 * u.uGal, uncertainty=0.1),
        Quantity.exact(1.5 * u.uGal),
        Quantity(3 * u.uGal, uncertainty=1.75),
    )
    for label in group:
        fit = group.consistency(reference=label)
        assert (
            fit.gravity.nominal == 1.5 * u.uGal
            and fit.gravity.uncertainty.std.magnitude == 0
        )
        assert fit.table.weight.tolist() == [0, 1, 0]
        assert fit.table.loc["B", "residual_ugal"] == 0
        assert np.isnan(fit.table.loc["B", "standardized"])


def test_invalid_or_singular_consistency():
    error = Quantity(0 * u.uGal, uncertainty=1)
    with pytest.raises(ValueError, match="two visits"):
        visits(error).consistency()
    with pytest.raises(KeyError):
        sample().consistency(reference="other")
    for group in (visits(error, error), visits(error, 2 * error, 3 * error)):
        with pytest.raises(ValueError, match="nonsingular"):
            group.consistency()
    with pytest.raises(ValueError, match="Nonfinite"):
        visits(
            Quantity.exact(0 * u.uGal), Quantity(1e60 * u.uGal, uncertainty=1e-120)
        ).consistency()


def test_large_common_error_retained_and_residual_precision():
    zero = Quantity(0 * u.uGal, uncertainty=1e12)
    a = Quantity(981000000 * u.uGal, uncertainty=1)
    b = Quantity((981000000 + 2**-22) * u.uGal, uncertainty=2)
    fit = visits(a + zero, b + zero).consistency()
    assert fit.gravity.uncertainty.std.magnitude == 1e12
    np.testing.assert_allclose(
        fit.residuals.nominal.magnitude,
        np.array([-0.2, 0.8]) * 2**-22,
        atol=1e-22,
        rtol=0,
    )
    assert fit.chi_square == pytest.approx(2**-44 / 5, rel=1e-14, abs=0)
