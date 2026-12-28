"""Synthetic controls for joint absolute, relative and vertical adjustment."""

from dataclasses import replace

import pytest
from numpy.testing import assert_allclose
from thegeodesy import analysis, u
from thegeodesy.metrology import Quantity

from gmeterpy.analysis import (
    AbsoluteOccupation,
    InstrumentShift,
    RelativeGravityModel,
    RelativeTieBlock,
    VerticalTie,
    fit_calibrated_traverse,
    fit_joint_gravity,
    transfer_traverse,
)
from gmeterpy.meters.scintrex import calibrate_traverse
from gmeterpy.models import VerticalGravityProfile


@pytest.fixture
def visit():
    return AbsoluteOccupation(
        station="A",
        point="bolt",
        instrument="AG",
        start="2020-01-01",
        end="2020-01-01",
        height=1.2 * u.m,
        height_datum="mark",
        tide_system="zero-tide",
        correction_basis="survey",
        acquisition_id="absolute",
        reference="synthetic",
        observation_ids=("drop",),
        gravity=Quantity(979999700 * u.uGal, uncertainty=2),
    )


@pytest.fixture
def tie():
    return VerticalTie(
        id="up",
        station="A",
        start="low",
        end="high",
        epoch="day",
        tide_system="zero tide",
        height_datum="mark",
        gravity=Quantity(-300 * u.uGal, uncertainty=1),
    )


@pytest.fixture
def model():
    return RelativeGravityModel(reference="A", drift="linear", weighting="covariance")


# At 980 million µGal the binary64 spacing is about 1.2e-7 µGal.
# Allow two increments for the restored datum and 1e-9 µGal for mGal
# conversion and dense arithmetic on centred readings.
LEVELS = {"low": 20 * u.cm, "high": 1.2 * u.m}


@pytest.mark.parametrize("reference", ["A", "B"])
def test_raw_and_reduced_preserve_the_absolute_datum(
    prepared, visit, tie, model, reference
):
    item = prepared("ABA", [0, 19, 4])
    model = replace(model, reference=reference)
    loop = fit_calibrated_traverse(item, drift="linear")
    block = RelativeTieBlock.from_loop(
        loop.ties([("A", "B")]), name="line", epoch="day"
    )
    raw = model.bind([item], epoch="day")
    reduced = model.bind(epoch="day", ties=[block])

    # One common error changes the tie by 0.2 µGal and the measured height
    # by 1 mm. In the gradient the two terms add to 0.5 µGal/m.
    error = Quantity(0 * u.mm, uncertainty=1)
    levels = LEVELS | {"high": error + 1.2 * u.m}
    tie = replace(tie, gravity=tie.gravity + error * (0.2 * u.uGal / u.mm))
    for design in (raw, reduced):
        fit = fit_joint_gravity(design, [visit], [tie], heights=levels)
        slope = fit.parameter("profile", ("A", 1))

        # A = visit - slope * 1 m. The contrast B - A adds the variance
        # of the middle indication minus the mean of the two returns.
        assert fit.dof == 0
        assert fit.observation_ids == (*design.table.id, "absolute", "up")
        assert fit.height_ids == ("low", "high")
        assert_allclose(
            fit.gravity.nominal.m_as(u.uGal), [980000000, 980000017], rtol=0, atol=2e-7
        )
        assert_allclose(slope.nominal.m_as(u.uGal / u.m), -300, rtol=0, atol=1e-10)
        assert_allclose(
            fit.gravity.covariance(fit.gravity).m_as(u.uGal**2),
            [[5.25, 5.25], [5.25, 6.75]],
            rtol=0,
            atol=1e-11,
        )
        assert_allclose(
            fit.gravity.covariance(slope).m_as(u.uGal**2 / u.m),
            [-1.25, -1.25],
            atol=1e-12,
            rtol=0,
        )
        assert_allclose(
            fit.gravity.covariance(fit.adjusted_heights[1]).m_as(u.uGal * u.mm),
            [-0.5, -0.5],
            rtol=0,
            atol=1e-12,
        )


def test_correlated_height_moves_in_a_redundant_survey(prepared, visit, tie, model):
    design = model.bind([prepared("ABA", [0, 19, 4])], epoch="day")
    tie = replace(tie, gravity=Quantity(-299.7996 * u.uGal, uncertainty=0.2))
    error = Quantity(0 * u.m, uncertainty=0.001)
    other = replace(
        tie,
        id="second",
        end="other",
        gravity=Quantity(-301 * u.uGal, uncertainty=0.2) + error * (100 * u.uGal / u.m),
    )
    levels = LEVELS | {"other": error + 1.2 * u.m}

    fit = fit_joint_gravity(design, [visit], [tie, other], heights=levels)

    # Eliminating the second height gives the cost at slope a in µGal/m
    # (a + 299.7996)²/0.04 + (a + 301)²/(0.04 + (a - 100)² * 1e-6).
    # Its derivative vanishes at -300, with a +2 mm height correction.
    assert fit.dof == 1 and fit.iterations > 1
    assert_allclose(
        fit.parameter("profile", ("A", 1)).nominal.m_as(u.uGal / u.m),
        -300,
        rtol=0,
        atol=1e-8,
    )
    assert_allclose(
        fit.adjusted_heights.nominal.m_as(u.mm), [200, 1200, 1202], rtol=0, atol=1e-8
    )
    assert_allclose(
        fit.height_residuals.nominal.m_as(u.mm), [0, 0, -2], rtol=0, atol=1e-8
    )
    assert_allclose(
        fit.residuals.nominal.m_as(u.uGal),
        [0, 0, 0, 0, 0.2004, -0.4],
        rtol=0,
        atol=1e-8,
    )
    assert_allclose(fit.chi_square, 0.2004**2 / 0.04 + 5, rtol=0, atol=1e-8)
    with pytest.raises(analysis.ConvergenceError):
        fit_joint_gravity(
            design, [visit], [tie, other], heights=levels, max_iterations=1
        )


def test_fixed_quadratic_profile_with_reversed_tie_and_meter_step(
    prepared, visit, tie, model
):
    item = prepared("ABABAB", [0, 19, 4, 33, 18, 37], offset=-2)
    step = InstrumentShift(item.traverse.meter, "2020-01-01T02:30:00Z")
    design = replace(model, shifts=(step,)).bind([item], epoch="day")

    # Gravity varies as -302 h + 2 h² in µGal for h in metres.
    visit = replace(visit, gravity=visit.gravity + 0.8 * u.uGal)
    first = replace(tie, end="middle", gravity=Quantity(-150.1 * u.uGal, uncertainty=1))
    last = replace(
        tie,
        id="down",
        start="high",
        end="middle",
        gravity=Quantity(149.1 * u.uGal, uncertainty=1),
    )
    levels = LEVELS | {"middle": 700 * u.mm}
    fit = fit_joint_gravity(design, [visit], [first, last], heights=levels, degree=2)

    assert fit.dof == 2
    assert_allclose(
        fit.parameters.nominal.m_as(u.uGal),
        [980000000, 980000017, 0, 2, 10, -302, 2],
        rtol=0,
        atol=2e-7,
    )
    assert_allclose(
        fit.parameter("drift", item.traverse.key).nominal.m_as(u.uGal / u.h), 2
    )
    assert_allclose(fit.parameter("shift", step).nominal.m_as(u.uGal), 10)
    assert_allclose(fit.parameter("profile", ("A", 2)).nominal.m_as(u.uGal / u.m**2), 2)
    assert_allclose(fit.adjusted_heights.uncertainty.std.magnitude, 0)
    with pytest.raises(KeyError):
        fit.parameter("profile", ("B", 1))


def test_sensor_heights_replace_external_transfers(prepared, visit, tie, model):
    item = prepared("ABA", [-30, 19, -26], reverse=True)
    profiles = {
        p: VerticalGravityProfile(
            (0, -200), station=p, height_datum="mark", height_range=(0, 1)
        )
        for p in "AB"
    }
    sensor = Quantity(30 * u.cm, uncertainty=0.1)
    survey = transfer_traverse(
        item.traverse,
        profiles=profiles,
        heights={1: sensor, 2: 20 * u.cm, 3: sensor},
        height=20 * u.cm,
        height_datum="mark",
    )
    calibrated = calibrate_traverse(survey, [item.calibration], configuration="demo")
    design = model.bind([calibrated], epoch="day")

    fit = fit_joint_gravity(design, [visit], [tie], heights=LEVELS)

    # The earlier transfer used -200 µGal/m. The joint estimate uses -300
    # µGal/m, so the two readings at A are 30 µGal below their common level.
    assert_allclose(
        fit.gravity.nominal.m_as(u.uGal), [980000000, 980000017], rtol=0, atol=2e-7
    )
    assert_allclose(
        fit.gravity.covariance(sensor).m_as(u.uGal * u.mm),
        [0, -0.3],
        rtol=0,
        atol=1e-12,
    )
    assert set(fit.height_ids[2:]) == {(*item.traverse.key, k) for k in (1, 3)}


def test_checks_evidence_epoch_and_geometry(prepared, visit, tie, model):
    item = prepared("ABAA", [0, 19, 4, 6], reject=(3,))
    design = model.bind([item], epoch="day")

    for other in ("absolute", "drop", item.traverse.readings.ids[-1]):
        with pytest.raises(ValueError, match="Repeated"):
            fit_joint_gravity(design, [visit], [replace(tie, id=other)], heights=LEVELS)
    for visits, ties in (([visit, visit], [tie]), ([visit], [tie, tie])):
        with pytest.raises(ValueError, match="Repeated"):
            fit_joint_gravity(design, visits, ties, heights=LEVELS)
    for bad in (
        replace(tie, epoch="other"),
        replace(tie, tide_system="mean tide"),
        replace(tie, height_datum="other"),
        replace(tie, station="C"),
    ):
        with pytest.raises(ValueError, match=r"epoch|tide|station"):
            fit_joint_gravity(design, [visit], [bad], heights=LEVELS)
    with pytest.raises(ValueError, match="height per"):
        fit_joint_gravity(design, [visit], [tie], heights={"low": 0 * u.m})
    with pytest.raises(ValueError, match="Need vertical"):
        fit_joint_gravity(design, [replace(visit, station="B")], [tie], heights=LEVELS)
    with pytest.raises(ValueError, match="Outside measured"):
        fit_joint_gravity(
            design, [replace(visit, height=2 * u.m)], [tie], heights=LEVELS
        )
    with pytest.raises(analysis.RankError):
        fit_joint_gravity(design, [visit], [tie], heights=LEVELS, degree=2)
    with pytest.raises(ValueError, match="Unknown covariance"):
        fit_joint_gravity(
            design, [visit], [tie], heights=LEVELS | {"high": Quantity(1.2 * u.m)}
        )


def test_two_anchors_close_a_mixed_gravity_loop(prepared, visit, tie, model):
    item = prepared("AB", [0, 17])
    design = replace(model, drift="none").bind([item], epoch="day")
    a = replace(visit, gravity=Quantity(979999700 * u.uGal, uncertainty=1))
    b = replace(
        visit,
        station="B",
        acquisition_id="second",
        observation_ids=(),
        height=0.2 * u.m,
        gravity=Quantity(980000022 * u.uGal, uncertainty=1),
    )

    fit = fit_joint_gravity(design, [a, b], [tie], heights=LEVELS)

    # The 5 µGal misclosure b - a + up - (reading B - reading A)
    # divides equally between five independent unit-variance observations.
    assert fit.dof == 1
    assert_allclose(fit.chi_square, 5, atol=1e-9, rtol=0)
    assert_allclose(
        fit.residuals.nominal.m_as(u.uGal), [1, -1, -1, 1, 1], atol=1e-9, rtol=0
    )
    assert_allclose(
        fit.gravity.nominal.m_as(u.uGal), [980000002, 980000021], atol=2e-7, rtol=0
    )
    assert_allclose(
        fit.gravity.covariance(fit.gravity).m_as(u.uGal**2),
        [[1.2, 0.4], [0.4, 0.8]],
        atol=1e-12,
        rtol=0,
    )


def test_exact_tie_retains_height_uncertainty(prepared, visit, tie, model):
    design = model.bind([prepared("ABA", [0, 19, 4])], epoch="day")
    exact = replace(tie, gravity=Quantity.exact(-300 * u.uGal))
    levels = LEVELS | {"high": Quantity(1.2 * u.m, uncertainty=0.001)}

    fit = fit_joint_gravity(design, [visit], [exact], heights=levels)

    slope = fit.parameter("profile", ("A", 1))
    assert_allclose(slope.uncertainty.std.m_as(u.uGal / u.m), 0.3, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="positive definite"):
        fit_joint_gravity(design, [visit], [exact], heights=LEVELS)


def test_regional_contrast_keeps_small_closure(visit, tie, model):
    line = RelativeTieBlock(
        name="line",
        epoch="day",
        reference="synthetic",
        state=("CG-5", "007", "one"),
        pairs=(("A", "B"),),
        gravity=Quantity([1150000] * u.uGal, uncertainty=2),
        height=0.2 * u.m,
        height_datum="mark",
        tide_system="zero-tide",
        contributors=("regional",),
    )
    relative = model.bind(epoch="day", ties=[line])
    other = replace(
        visit,
        station="B",
        acquisition_id="second",
        observation_ids=(),
        height=0.2 * u.m,
        gravity=Quantity(981150000.5 * u.uGal, uncertainty=2),
    )

    fit = fit_joint_gravity(relative, [visit, other], [tie], heights=LEVELS)

    # Distribute 0.5 µGal in proportion to the four variances. A residual
    # tolerance of 1e-9 µGal allows four increments at the regional scale.
    assert_allclose(fit.chi_square, 0.25 / 13, rtol=0, atol=1e-10)
    assert_allclose(
        fit.residuals.nominal.m_as(u.uGal),
        [-2 / 13, -2 / 13, 2 / 13, 0.5 / 13],
        rtol=0,
        atol=1e-9,
    )
