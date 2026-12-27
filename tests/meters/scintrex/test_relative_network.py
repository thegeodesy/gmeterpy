"""Joint multi-meter adjustment, independent design controls and failure cases."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.analysis import InstrumentShift, NetworkRankError, RelativeGravityModel
from gmeterpy.meters.scintrex import ScintrexCG6


def test_known_step_and_lost_visit(prepared):
    # Retain times 0, 1, 2 and 4. A gap must not change the drift origin.
    a = prepared(
        "AABBB", [100, 102, 121, -500, 125], offset=-2, reject=(3,), reverse=True
    )

    def second(reject=()):
        return prepared(
            "AAB", [200, 199, 208], meter=ScintrexCG6, offset=-2, reject=reject
        )

    b = second()
    jump = InstrumentShift(a.traverse.meter, "2020-01-01T02:00:00Z")
    model = RelativeGravityModel(
        reference="A", drift="linear", shifts=[jump], weighting="covariance"
    )
    fit = model.adjust([b, a], epoch="week")
    assert fit.problem.rank == 6 and fit.dof == 1
    assert_allclose(
        fit.parameters.nominal.magnitude, [10, 100, 200, 2, -1, 7], rtol=0, atol=1e-9
    )
    assert_allclose(
        fit.parameter("drift", b.traverse.key).nominal.m_as(u.uGal / u.h), -1
    )
    assert_allclose(
        fit.covariance().magnitude[np.ix_([0, 5], [0, 5])],
        [[6, -6], [-6, 9.5]],
        atol=1e-12,
    )
    assert abs(fit.chi_square) < 1e-16
    assert_allclose(fit.table.leverage.sum(), 6)
    assert_allclose(fit.table.residual_ugal, 0, atol=1e-9)
    assert fit.table.id.tolist()[:4] == list(reversed(a.traverse.readings.accepted))
    assert fit.problem.table.elapsed_h.iloc[3] == 4
    assert fit.parameter("gravity", "A").uncertainty.std.magnitude == 0
    with pytest.raises(KeyError):
        fit.parameter("gravity", "C")

    lost = model.bind([a, second((2,))], epoch="week")
    g, step = ("gravity", "B"), ("shift", jump)
    assert (
        lost.rank == 5 and not lost.estimable({g: 1}) and not lost.estimable({step: 1})
    )
    assert lost.estimable({g: 1, step: 1})
    with pytest.raises(NetworkRankError) as err:
        lost.adjust()
    assert err.value.rank == 5 and set(err.value.unresolved) == {g, step}
    with pytest.raises(ValueError, match="Unknown"):
        lost.estimable({("gravity", "missing"): 1})


def test_meter_zero_continuity(prepared):
    a = prepared("ABA", [0, 12, 0])

    def second(state):
        return prepared("BCB", [10, 20, 10], start=4, loop="east", state=state)

    model = RelativeGravityModel(reference="A", drift="none")
    common = model.adjust([second("one"), a], epoch="day")
    split = model.adjust([second("two"), a], epoch="day")
    # With a common zero average all readings at each point.
    assert_allclose(
        common.gravity.nominal.magnitude, [0, 32 / 3, 20], rtol=0, atol=1e-9
    )
    assert_allclose(common.gravity.uncertainty.std.magnitude**2, [0, 5 / 6, 1.5])
    assert_allclose(split.gravity.nominal.magnitude, [0, 12, 22], atol=1e-9, rtol=0)
    assert_allclose(split.gravity.uncertainty.std.magnitude**2, [0, 1.5, 3])
    pairs = [("A", "C"), ("B", "C")]
    other = replace(model, reference="C").adjust([a, second("one")], epoch="day")
    assert_allclose(
        common.ties(pairs).table.delta_ugal, other.ties(pairs).table.delta_ugal
    )
    assert_allclose(
        common.ties(pairs).covariance().m_as(u.uGal**2),
        other.ties(pairs).covariance().m_as(u.uGal**2),
    )
    assert_allclose(common.table.residual_ugal, other.table.residual_ugal, atol=1e-10)


def test_known_covariance_and_shared_scale(prepared):
    scale = Quantity(1.0, uncertainty=0.0005)
    a = prepared("ABA", [0, 11, 2], scale=scale, offset=500.0)
    b = prepared(
        "ABA", [1, 9, 1], meter=ScintrexCG6, scale=scale, offset=5.0, error=2 * u.uGal
    )
    model = RelativeGravityModel(reference="A", drift="linear", weighting="covariance")
    result = model.adjust([a, b], epoch="day")
    x = result.problem.matrix
    # The independent measurements have diagonal covariance plus one common scale mode.
    y = result.problem.values.nominal.magnitude
    cov = np.diag([1.0] * 3 + [4.0] * 3) + np.outer(y, y) * 0.0005**2
    white = np.linalg.inv(np.linalg.cholesky(cov))
    pinv = np.linalg.pinv(white @ x) @ white
    assert_allclose(result.parameters.nominal.magnitude, pinv @ y, rtol=0, atol=1e-7)
    assert_allclose(
        result.covariance().magnitude, pinv @ cov @ pinv.T, rtol=1e-9, atol=1e-8
    )
    residual = y - x @ result.parameters.nominal.magnitude
    assert_allclose(result.chi_square, residual @ np.linalg.solve(cov, residual))
    q = np.eye(len(y)) - x @ pinv
    assert_allclose(
        result.table.residual_std_ugal**2, np.diag(q @ cov @ q.T), atol=1e-9
    )
    assert_allclose(result.table.leverage, np.diag(x @ pinv), atol=1e-9)


def test_unknown_weights_and_rank(prepared):
    item = prepared("ABC", [1, 2, 3], error=None)
    model = RelativeGravityModel(reference="A", drift="none", weighting="equal")
    fit = model.adjust([item], epoch="early")
    assert fit.gravity.uncertainty.missing and fit.chi_square is None
    with pytest.raises(ValueError, match="positive reading"):
        replace(model, weighting="reading").bind([item], epoch="early")
    with pytest.raises(NetworkRankError):
        replace(model, drift="linear").adjust([item], epoch="early")
    with pytest.raises(ValueError, match="reference"):
        replace(model, reference="D").bind([item], epoch="day")
    disconnected = prepared("DE", [3, 4], meter=ScintrexCG6)
    with pytest.raises(NetworkRankError):
        model.adjust([item, disconnected], epoch="day")
    with pytest.raises(ValueError, match="offset"):
        InstrumentShift(item.traverse.meter, "2020-01-01")
    shift = InstrumentShift(item.traverse.meter, "2020-02-01T00:00Z")
    with pytest.raises(ValueError, match="both sides"):
        replace(model, shifts=[shift]).bind([item], epoch="day")
    missing = prepared("ABC", [1, 2, 3], reject=(0, 1, 2))
    with pytest.raises(ValueError, match="No accepted"):
        model.bind([missing], epoch="day")
    changed = prepared(
        "ABC", [2, 4, 6], loop="return", start=7, scale=Quantity.exact(2)
    )
    with pytest.raises(ValueError, match="scale"):
        model.bind([item, changed], epoch="day")


@pytest.mark.parametrize("shared", [True, False], ids=["common-scale", "two-scales"])
def test_opposite_ties_with_equal_calibration_labels(prepared, shared):
    """Only a shared calibration induces covariance between the two meters."""
    scale = Quantity(1.0, uncertainty=0.001, name="standard")
    other = scale if shared else Quantity(1.0, uncertainty=0.001, name="standard")
    west = prepared("ABA", [0, 1000, 0], scale=scale, offset=-2)
    east = prepared("ACA", [0, -1000, 0], meter=ScintrexCG6, scale=other, offset=-2)
    model = RelativeGravityModel(reference="A", drift="none", weighting="covariance")

    fit = model.adjust([east, west], epoch="day")
    gravity = fit.gravity

    # Each tie has variance 1 + 1/2 from the readings and 1 from the
    # scale in µGal². Opposite indications reverse the shared response.
    # Allow roundoff in the native mGal conversion and dense projection.
    cross = -1 if shared else 0
    assert fit.dof == 2
    assert_allclose(gravity.nominal.m_as(u.uGal), [0, 1000, -1000], rtol=0, atol=1e-9)
    assert_allclose(
        gravity.covariance(gravity).m_as(u.uGal**2),
        [[0, 0, 0], [0, 2.5, cross], [0, cross, 2.5]],
        rtol=0,
        atol=1e-12,
    )
    assert_allclose(
        gravity.covariance(scale).m_as(u.uGal),
        [0, 0.001, cross * 0.001],
        rtol=0,
        atol=1e-15,
    )
