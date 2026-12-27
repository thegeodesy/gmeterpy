"""Check complete dated coverage and independent noise contributions."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.analysis import NetworkRevision, RelativeGravityModel
from gmeterpy.meters.scintrex import NoiseRecord, ScintrexCG5, ScintrexCG6, apply_noise


def record(item, **options):
    return NoiseRecord(
        meter=item.traverse.meter,
        configuration="demo",
        reference="independent survey",
        valid_from="2019-12-31T21:00:00-03:00",
        valid_until="2020-01-02",
        duration=1 * u.min,
        installation_std=0.002 * u.mGal,
        serial_std=3 * u.uGal,
        decay=1 * u.h,
        **options,
    )


@pytest.mark.parametrize("meter", [ScintrexCG5, ScintrexCG6])
def test_correlated_readings(prepared, meter):
    item = prepared(
        "AAABBA",
        [1, 2, 4, 12, 13, 6],
        meter=meter,
        error=None,
        reverse=True,
        reject=[1],
    )
    r = record(item, reading_std=1 * u.uGal)
    data = apply_noise(item, [replace(r, configuration="other"), r])
    assert item.noise is None and item.values.uncertainty.missing
    assert_array_equal(data.values.nominal.magnitude, item.values.nominal.magnitude)
    model = RelativeGravityModel(reference="A", drift="linear", weighting="covariance")
    root = NetworkRevision.start(
        [data], model=model, epoch="test", reason="dated study"
    )
    design = root.fit.problem
    ix = np.array([0, 2, 3, 4, 5])
    same = np.equal.outer([1, 1, 2, 2, 3], [1, 1, 2, 2, 3])
    cov = np.eye(5) + same * (4 + 9 * np.exp(-abs(np.subtract.outer(ix, ix))))
    assert_allclose(design.working_covariance(), cov, atol=1e-12)
    assert design.weighting().noise_reference.tolist() == [r.reference] * 5
    assert data.table.noise_record.tolist() == [r.key] * 6
    assert_allclose(
        replace(model, weighting="reading")
        .bind([data], epoch="test")
        .weighting()
        .weight,
        1,
    )
    back = root.revise(accept=item.traverse.readings.ids[-2], reason="restore")
    assert_allclose(back.fit.problem.working_covariance()[np.ix_(ix, ix)], cov)
    altered = replace(data, noise=replace(data.noise, reading=data.noise.reading * 2))
    with pytest.raises(ValueError, match="inputs"):
        NetworkRevision.replay([altered], back.recipe())
    fresh = apply_noise(item, [r])
    restored = NetworkRevision.replay([fresh], back.recipe())
    assert_allclose(
        restored.fit.covariance().magnitude, back.fit.covariance().magnitude
    )
    with pytest.raises(ValueError, match="inputs"):
        NetworkRevision.replay(
            [apply_noise(item, [replace(r, reference="other")])], back.recipe()
        )


def test_preserve_shared_terms(prepared):
    scale = Quantity(1.01, uncertainty=0.01)
    a = prepared("ABBA", [0, 12, 13, 2], scale=scale)
    r = replace(record(a), serial_std=0 * u.uGal, decay=None)
    noisy = apply_noise(a, [r])
    drift = noisy.values - a.values
    assert_allclose(
        drift.covariance(drift).magnitude,
        4 * np.equal.outer([0, 1, 1, 2], [0, 1, 1, 2]),
    )
    assert_allclose(noisy.noise.reading.uncertainty.std.magnitude, 1.01)
    assert_allclose(
        noisy.values.covariance(a.values).magnitude,
        a.values.covariance(a.values).magnitude,
    )
    b = prepared("ABBA", [0, 12, 13, 2], scale=scale, error=None)
    result = apply_noise(b, [replace(r, reading_std=1.01 * u.uGal)])
    assert_allclose(
        result.values.covariance(result.values).magnitude,
        noisy.values.covariance(noisy.values).magnitude,
    )


def test_coverage_and_conflicts(prepared):
    a = prepared("ABA", [1, 12, 3], reject=[0, 2])
    r = record(a)
    for records in (
        [],
        [r, r],
        [replace(r, duration=30 * u.s)],
        [replace(r, valid_from="2020-01-01T00:00:01")],
        [replace(r, valid_until="2020-01-01T02:00:00")],
    ):
        with pytest.raises(ValueError, match="covering"):
            apply_noise(a, records)
    with pytest.raises(ValueError, match="replace"):
        apply_noise(a, [replace(r, reading_std=2 * u.uGal)])
    with pytest.raises(ValueError, match="missing"):
        apply_noise(prepared("ABA", [1, 12, 3], error=None), [r])
    with pytest.raises(ValueError, match="without"):
        apply_noise(apply_noise(a, [r]), [r])
    for options in (
        dict(installation_std=-1 * u.uGal),
        dict(duration=0 * u.s),
        dict(decay=None),
        dict(valid_until="2019-01-01"),
        dict(serial_std=np.nan * u.uGal),
        dict(meter=("X", "1")),
    ):
        with pytest.raises(ValueError):
            replace(r, **options)
    with pytest.raises(TypeError):
        replace(r, duration=1)


def test_reduced_provenance(prepared):
    from gmeterpy.analysis import RelativeTieBlock, fit_calibrated_traverse

    item = prepared("ABBA", [1, 12, 13, 4])
    data = apply_noise(item, [record(item)])
    ties = fit_calibrated_traverse(data, drift="linear").ties()
    block = RelativeTieBlock.from_loop(ties, name="short", epoch="t")
    assert data.noise.record.reference in block.reference
    assert_allclose(
        block.gravity.covariance(block.gravity).magnitude, ties.covariance().magnitude
    )
