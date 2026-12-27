"""Independent calibration geometry, rank and covariance checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import block_diag
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.analysis import RelativeGravityModel, scintrex_variances, variance_design
from gmeterpy.meters.scintrex import NoiseRecord, ScintrexCG6, apply_noise


@pytest.mark.parametrize(
    "stops,average,rank,dof", [(3, True, 0, 0), (5, True, 2, 4), (5, False, 4, 74)]
)
def test_calibration_line(stops, average, rank, dof):
    # One shared span and independent meter zeros, rates and scales.
    times = np.arange(8)
    r = (np.eye(8) + np.exp(-abs(np.subtract.outer(times, times)) / 2)) / 2
    c = r.mean()
    assert_allclose(c, 0.257594, rtol=0, atol=5e-7)
    level = np.repeat(np.arange(stops) % 2, 8)
    t = np.repeat(np.arange(stops), 8) + np.tile((times - 3.5) / 60, stops)
    single = np.column_stack([np.ones(len(t)), t, level * 10000])
    x = block_diag(single, single, np.ones((1, 1)))
    x[:-1, -1] = np.tile(level, 2)
    mean = np.kron(np.eye(stops), np.ones((1, 8)) / 8)
    reduction = block_diag(mean, mean, np.ones((1, 1))) if average else np.eye(len(x))
    n = len(reduction)
    shapes = {}
    known = np.zeros((len(x), len(x)))
    known[-1, -1] = 0.25
    for meter in range(2):
        for name, shape in (("reading", r), ("installation", np.ones((8, 8)))):
            block = np.zeros_like(known)
            subset = slice(meter * len(t), (meter + 1) * len(t))
            block[subset, subset] = np.kron(np.eye(stops), shape)
            if name == "installation":
                known += 0.09 * block
            shapes[meter, name] = reduction @ block @ reduction.T
    design = variance_design(
        np.zeros(n) * u.uGal,
        reduction @ x,
        shapes,
        fixed=(reduction @ known @ reduction.T) * u.uGal**2,
    )
    assert design.functional_rank == 7
    assert design.contrasts.shape == (dof, n)
    assert design.rank == rank
    assert_allclose(design.contrasts @ design.matrix, 0, atol=1e-10)
    assert len(design.unresolved) == (4 if average else 0)
    assert design.estimable({(0, "reading"): c, (0, "installation"): 1}) == (stops == 5)
    if dof:
        k = design.contrasts
        assert_allclose(
            k.T @ k,
            np.eye(n) - design.matrix @ np.linalg.pinv(design.matrix),
            atol=1e-10,
        )
        for a, q in zip(design.projected, shapes.values(), strict=True):
            assert_allclose(a, k @ q @ k.T, atol=1e-12)


def test_covariance_and_rank(prepared):
    scale = Quantity(1, uncertainty=1e-5)
    a = prepared("AAABBBBAA", [0, 0, 1, 11, 12, 10, 10, 0, 1], scale=scale)
    b = prepared("ABBBA", [101, 112, 113, 114, 105], meter=ScintrexCG6, scale=scale)
    model = RelativeGravityModel(reference="A", drift="linear")
    design = model.bind([b, a], epoch="test")
    d = scintrex_variances(design)
    assert d.rank == 4 and not d.unresolved
    shared = design.values.nominal.magnitude * 1e-5
    assert_allclose(d.fixed, np.outer(shared, shared))
    assert_allclose(
        d.covariance({k: int(k[-1] == "reading") for k in d.labels}).magnitude,
        design.values.covariance(design.values).magnitude,
    )

    r = NoiseRecord(
        meter=a.traverse.meter,
        configuration="demo",
        reference="test",
        duration=60 * u.s,
        installation_std=2 * u.uGal,
        serial_std=3 * u.uGal,
        decay=1 * u.h,
        valid_from="2020-01-01",
        valid_until="2020-01-02",
    )
    assigned = model.bind([apply_noise(a, [r])], epoch="test")
    study = scintrex_variances(
        assigned, terms=["reading_multiplier", "installation", "serial_multiplier"]
    )
    start = dict(zip(study.labels, [1, 4 * u.uGal**2, 1], strict=True))
    cov = study.covariance(start)
    assert_allclose(
        cov.magnitude, assigned.values.covariance(assigned.values).magnitude
    )
    start[study.labels[0]] = 4
    assert_allclose(
        (study.covariance(start) - cov).magnitude, 3 * np.eye(9), atol=1e-11
    )


def test_dependent_shapes_and_validation(prepared):
    x = np.ones((4, 1))
    y = np.arange(4) * u.uGal
    a, b = np.diag([1, 0, 0, 0]), np.diag([0, 1, 1, 1])
    d = variance_design(y, x, {"a": a, "b": b, "both": a + b})
    assert d.rank == 2 and len(d.unresolved) == 3
    assert d.estimable({"a": 1, "both": 1})
    assert not d.estimable({"a": 1, "b": 1})
    with pytest.raises(ValueError, match="deterministic"):
        variance_design(y, x, {"a": a})
    with pytest.raises(ValueError, match="semidefinite"):
        variance_design(y, x, {"a": -a})
    with pytest.raises(ValueError, match="labels"):
        d.covariance({"a": 1})
    with pytest.raises(ValueError, match="nonnegative"):
        d.covariance(dict(a=1, b=-1, both=1))

    model = RelativeGravityModel(reference="A", drift="none", weighting="setup")
    item = prepared("ABA", [1, 2, 3], error=None)
    p = model.bind([item], epoch="e")
    assert scintrex_variances(p).rank == 1
    with pytest.raises(ValueError, match="Unknown fixed"):
        scintrex_variances(p, terms=["installation"])
    with pytest.raises(ValueError, match="overlap"):
        scintrex_variances(p, terms=["reading", "reading_multiplier"])
    with pytest.raises(ValueError, match="serial"):
        scintrex_variances(p, terms=["serial_multiplier"])


def test_multiplier_scaling_and_exact_contrasts():
    x = np.ones((3, 1))
    q = np.diag([1.0, 0, 0])
    design = variance_design(
        [1, 2, 2] * u.uGal, x, {"large": 1e16 * q * u.uGal**2, "small": q}
    )
    assert design.contrasts.shape == (1, 3)
    assert design.rank == 1
    assert design.unresolved == ("large", "small")
    assert design.estimable({"large": 1e16, "small": 1})
    assert_allclose(
        design.covariance({"large": 1e-16, "small": 1e-6 * u.mGal**2}).magnitude, 2 * q
    )


def test_common_zero_does_not_hide_reading_precision():
    x = np.ones((4, 1))
    y = np.arange(4) * u.uGal
    shared = np.ones((4, 4)) * 1e15
    design = variance_design(
        y, x, {"zero": shared}, fixed=(shared + np.eye(4)) * u.uGal**2
    )
    assert design.contrasts.shape == (3, 4) and design.rank == 0
    assert_allclose(design.projected_fixed, np.eye(3), atol=1e-13)
    with pytest.raises(ValueError, match="semidefinite"):
        variance_design(
            y, x, {"white": np.eye(4)}, fixed=(shared - np.eye(4)) * u.uGal**2
        )
