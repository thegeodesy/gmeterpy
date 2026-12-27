"""Independent closure and method of moments checks."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from gmeterpy.analysis import (
    InstrumentShift,
    RelativeGravityModel,
    installation_repeatability,
)
from gmeterpy.meters.scintrex import ScintrexCG6


def test_unequal_returns(prepared):
    # A at 0, 6. B at 1, 4. Drift +2 per hour. Second B high by 5.
    left = prepared("ABCCBCA", [0, 12, 4, 6, 23, 10, 12], reject=[3, 5], reverse=True)
    right = prepared("AA", [100, 102], meter=ScintrexCG6, starts=[1])
    model = RelativeGravityModel(reference="A", drift="linear")
    design = model.bind([left, right], epoch="week")
    studies = installation_repeatability(design)
    d = studies[left.traverse.meter, "demo"]
    assert d.returns.kind.tolist() == ["return", "return"]
    assert d.returns.elapsed_h.tolist() == [3, 6]
    assert_allclose(d.differences.nominal.magnitude, [11, 12], atol=1e-8)
    assert_allclose(d.contrasts, [[1, -0.5]], atol=1e-13)
    assert_allclose(d.matrix @ design.matrix, 0, atol=1e-13)
    assert_allclose(d.closures.nominal.magnitude, [5], atol=1e-8)
    assert_allclose(d.closures.uncertainty.std.magnitude**2, [2.5])
    assert_allclose(d.offsets @ d.offsets.T, [[2.5]])
    assert_allclose(d.variance_ugal2, 9)
    other = studies[right.traverse.meter, "demo"]
    assert other.returns.kind.tolist() == ["reinstallation"]
    assert other.closures is None and np.isnan(other.variance_ugal2)
    assert other.matrix.shape == (0, len(design.table))

    shift = InstrumentShift(left.traverse.meter, "2020-01-01T04:00:00Z")
    step = replace(model, shifts=[shift]).bind([left], epoch="week")
    assert next(iter(installation_repeatability(step).values())).closures is None


def test_overlapping_returns(prepared):
    item = prepared("AAAAAA", [1, 3, 2, 2, 3, 1], starts=[2, 4])
    model = RelativeGravityModel(reference="A", drift="none", weighting="setup")

    def study(x):
        return next(
            iter(installation_repeatability(model.bind(x, epoch="week")).values())
        )

    d = study([item])
    assert_allclose(
        d.differences.covariance(d.differences).magnitude, [[1, 0.5], [0.5, 1]]
    )
    assert_allclose(d.variance_ugal2, -0.5)
    assert_allclose(d.offsets @ d.offsets.T, [[2, 1], [1, 2]])
    assert len(d.setups.ids[0]) == 2
    missing = study([prepared("ABA", [0, 1, 5], error=None)])
    assert np.isnan(missing.variance_ugal2) and missing.closures.uncertainty.missing
    single = study([prepared("AB", [1, 2])])
    assert single.returns.empty and single.differences is None
    assert single.matrix.shape == (0, 2)
    with pytest.raises(TypeError, match="design"):
        installation_repeatability(item)


def test_separate_origins_and_rates(prepared):
    first = prepared("ABBA", [0, 11, 12, 3], starts=[2])
    second = prepared(
        "ABBA", [100, 112, 114, 106], starts=[2], loop="east", start=5, state="reset"
    )
    design = RelativeGravityModel(reference="A", drift="linear").bind(
        [second, first], epoch="week"
    )
    d = next(iter(installation_repeatability(design).values()))
    assert d.matrix.shape == (3, 8)
    assert_allclose(d.matrix @ design.matrix, 0, atol=1e-13)
    assert_allclose(d.closures.nominal.magnitude, 0, atol=1e-8)
    assert_allclose(d.variance_ugal2, -1)


def test_previous_installation_including_rejections(prepared):
    a = prepared("AAA", [1, 100, 2], starts=[1, 2], reject=[1])
    b = prepared("BA", [10, 3], state="east", loop="other", start=4)
    design = RelativeGravityModel(reference="A", drift="none").bind(
        [a, b], epoch="week"
    )
    study = next(iter(installation_repeatability(design).values()))
    assert study.returns.kind.tolist() == ["reinstallation", "new traverse"]
    assert_allclose(study.closures.nominal.magnitude, [1], atol=1e-9)


def test_classify_whole_interval(prepared):
    a = prepared("ABAA", [0, 12, 2, 3], starts=[3], reject=[1])
    design = RelativeGravityModel(reference="A", drift="none").bind([a], epoch="week")
    d = next(iter(installation_repeatability(design).values()))
    assert d.returns.kind.tolist() == ["return", "return"]
    assert_allclose(d.differences.nominal.magnitude, [2, 3], atol=1e-9)
