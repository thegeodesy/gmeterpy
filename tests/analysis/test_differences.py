"""Independent matrix controls for directed changes of absolute gravity."""

import numpy as np
import pytest
from astropy import units as u

from gmeterpy import Quantity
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
    np.testing.assert_array_equal(collection.covariance().to_value(u.uGal**2), c)
    np.testing.assert_array_equal(
        differences.covariance().to_value(u.uGal**2), expected
    )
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
    np.testing.assert_array_equal(selected.covariance().value, reduced @ c @ reduced.T)
    assert selected.table.start.tolist() == ["C", "A"]
    assert collection.differences([("B", "C")]).gravity.nominal.shape == (1,)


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
    assert unrelated.covariance().value[0, 1] == 0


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
        collection.covariance(known_only=True).value, np.diag([1, 4])
    )
    np.testing.assert_array_equal(collection.differences().covariance().value, [[5]])
    row = collection.source_table("A", "B").set_index("source").loc["unknown"]
    assert row.cancels and not row.missing and row.std_ugal == 0
    assert np.isnan(row.covariance_ugal2)

    partial = visits(a + zero, b).differences()
    assert partial.table.missing.iloc[0] == ("unknown",)
    assert np.isnan(partial.table.std_ugal.iloc[0])
    assert partial.covariance(known_only=True).value.item() == 5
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
