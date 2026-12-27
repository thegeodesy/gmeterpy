"""Independent contrast and shared scale checks for two physical meters."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.analysis import compare_meters, fit_calibrated_traverse
from gmeterpy.meters.scintrex import ScintrexCG6


def test_directed_correlated_comparison(prepared):
    a = prepared("ABC", [0, 10, 20], reverse=True)
    b = prepared("CBA", [20, 8, 0], meter=ScintrexCG6, offset=5011.0)
    pairs = [("A", "B"), ("B", "C"), ("A", "C"), ("B", "A")]
    result = compare_meters(a, b, epoch="day", drift="none", pairs=pairs)
    assert_allclose(result.table.difference_ugal, [2, -2, 0, -2], atol=2e-9, rtol=0)
    d = np.array([[-1, 1, 0], [0, -1, 1], [-1, 0, 1], [1, -1, 0]])
    assert_allclose(result.covariance().magnitude, 2 * d @ d.T, atol=1e-12)
    assert_allclose(result.table.standardized, [1, -1, 0, -1], atol=2e-9)
    check = result.consistency()
    assert check.dof == 2 and check.basis == tuple(pairs[:2])
    assert check.chi_square == pytest.approx(4 / 3)
    assert check.p_value == pytest.approx(np.exp(-2 / 3))
    switched = compare_meters(b, a, epoch="day", drift="none", pairs=pairs[::-1])
    assert_allclose(
        switched.gravity.nominal.m_as(u.uGal),
        -result.gravity.nominal.m_as(u.uGal)[::-1],
    )
    assert switched.consistency().chi_square == pytest.approx(check.chi_square)


def test_shared_error_and_different_drift(prepared):
    common = Quantity(1.0, uncertainty=0.01)
    a = prepared("ABA", [0, 12, 4], scale=common)
    b = prepared("ABA", [0, 9, -2], meter=ScintrexCG6, scale=common)
    same = compare_meters(a, b, epoch="day", drift="linear")
    assert same.left.fit.calibrated is a
    assert same.left.fit.chi_square is None
    assert_allclose(same.left.fit.drift_rate.nominal.magnitude, 2)
    assert_allclose(same.right.fit.drift_rate.nominal.magnitude, -1)
    assert_allclose(same.covariance().magnitude, [[3.0]])
    independent = prepared(
        "ABA", [0, 9, -2], meter=ScintrexCG6, scale=Quantity(1.0, uncertainty=0.01)
    )
    diff = compare_meters(a, independent, epoch="day", drift="linear")
    assert_allclose(diff.covariance().magnitude, [[3.02]])


def test_unknown_uncertainty_and_context(prepared):
    a = prepared("ABC", [0, 12, 20], error=None)

    def other(**kwargs):
        return prepared("AB", [0, 10], meter=ScintrexCG6, **kwargs)

    def compare(b, **kwargs):
        return compare_meters(
            a, b, epoch="day", drift="none", weighting="equal", **kwargs
        )

    result = compare(other())
    assert result.left.pairs == (("A", "B"),)
    assert result.table.standardized.isna().all()
    with pytest.raises(ValueError, match="Unknown"):
        result.consistency()
    with pytest.raises(ValueError, match="height"):
        compare(other(level=0.3 * u.m))
    with pytest.raises(ValueError, match="height"):
        compare(other(datum="floor"))
    with pytest.raises(ValueError, match="tide"):
        compare(other(tide="different"))
    with pytest.raises(KeyError):
        compare(other(), pairs=[("A", "C")])
    with pytest.raises(ValueError, match="distinct"):
        compare(prepared("AB", [0, 10], start=5, loop="two"))
    with pytest.raises(ValueError, match="positive"):
        fit_calibrated_traverse(a, drift="none")
    with pytest.raises(ValueError, match="Reference"):
        fit_calibrated_traverse(other(), drift="none", reference="C")


def test_unit_roundoff_and_shared_calibration_evidence(prepared):
    from dataclasses import replace

    a = prepared("AB", [0, 10], level=102 * u.mm)
    b = prepared("AB", [0, 11], meter=ScintrexCG6, level=0.102 * u.m)
    result = compare_meters(a, b, epoch="day", drift="none")
    assert_allclose(result.gravity.nominal.magnitude, [-1.0])
    source = b.table.iloc[0]
    for args in [
        dict(contributors=b.traverse.readings.ids),
        dict(source_rows=[(source.source, source.source_line)]),
    ]:
        used = replace(a, calibration=replace(a.calibration, **args))
        with pytest.raises(ValueError, match="overlap"):
            compare_meters(used, b, epoch="day", drift="none")
