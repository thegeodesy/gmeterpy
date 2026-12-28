"""Dated instrument uncertainties for repeated UTC epochs and paired revisions."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.meters.freefall.effective_height import (
    free_fall_effective_measurement_height,
)
from gmeterpy.meters.gabl import (
    CalibrationCertificate,
    CalibrationSchedule,
    UncertaintyInputs,
)
from gmeterpy.models import VerticalGravityProfile

BEGIN = "2025-01-01T00:00:00Z"
CHANGE = "2025-01-01T01:00:06+01:00"
END = "2025-01-01T00:00:12"
PRESSURE = u.mmHg
FACTOR = u.uGal / PRESSURE


def certificate(**changes):
    fields = dict(
        instrument="counter-3",
        configuration="mode A",
        parameter="clock_scale",
        certificate_id="C",
        version="1",
        valid_from=BEGIN,
        valid_until=END,
        value=Quantity(1, uncertainty=5e-10, name="oscillator"),
        reference="bench report",
    )
    return CalibrationCertificate(**(fields | changes))


def schedule(*records):
    return CalibrationSchedule(
        instrument="counter-3", configuration="mode A", certificates=records
    )


def test_adjacent_records_cover_repeated_epochs_including_exclusions(fitted_project):
    early = certificate(valid_until=CHANGE)
    late = certificate(
        valid_from=CHANGE,
        certificate_id="D",
        value=Quantity(1, uncertainty=1e-9, name="replacement"),
    )
    changes = schedule(late, early)
    base = fitted_project.snapshot()
    revised = base.assign_calibrations(changes, reason="Log confirms handover")
    trace = revised.calibration_assignments

    assert revised.parent is base
    assert revised.record.operation == "calibration"
    assert revised.record.reason == "Log confirms handover"
    assert revised.record.added == revised.record.removed == ()
    assert revised.gravity == base.gravity
    pd.testing.assert_frame_equal(
        revised.drop_review, base.drop_review, check_exact=True
    )
    assert tuple(trace.id) == base.estimate().input_ids
    assert trace.time.duplicated().sum() == 12
    assert trace.time.iloc[12] == late.valid_from == early.valid_until
    assert trace.certificate_id.tolist() == ["C"] * 12 + ["D"] * 12
    assert trace.reference.unique().tolist() == ["bench report"]
    assert base.calibration_assignments.empty
    trace.loc[0, "version"] = "edited"
    assert revised.calibration_assignments.version.iloc[0] == "1"

    # At fixed fringe counts, g scales as LF² and the light term as L²F³.
    # Each period has one common frequency error, even across repeated epochs.
    rows = fitted_project.data
    weights = np.array(revised.estimate().weights)
    response = weights * (2 * rows.g + 3 * rows.c_dop).to_numpy()
    table = revised.estimate().uncertainty_budget.table().set_index("source")
    assert table.loc["oscillator", "signed"] == pytest.approx(
        response[:12].sum() * 5e-10, abs=1e-14
    )
    assert table.loc["replacement", "signed"] == pytest.approx(
        response[12:].sum() * 1e-9, abs=1e-14
    )
    reviewed = revised.revise_screening(reinstate=trace.id.iloc[0], reason="Check fit")
    pd.testing.assert_frame_equal(
        reviewed.calibration_assignments, revised.calibration_assignments
    )
    assert reviewed.record.accepted == revised.record.accepted + 1


def test_submicrosecond_drops_around_a_whole_second_boundary(fitted_project):
    first = certificate(valid_until=CHANGE)
    second = certificate(certificate_id="D", valid_from=CHANGE)
    epochs = fitted_project.data.index.as_unit("ns").to_numpy(copy=True)
    boundary = np.datetime64("2025-01-01T00:00:06", "ns")
    epochs[11:14] = boundary + np.arange(-1, 2, dtype="timedelta64[ns]")
    fitted_project.data.index = pd.DatetimeIndex(epochs, name="time")
    inputs = UncertaintyInputs(clock_scale=schedule(first, second))

    result = fitted_project.reprocess().estimate(inputs)

    assert result.calibration_assignments.certificate_id.iloc[11:14].tolist() == [
        "C",
        "D",
        "D",
    ]


def test_correlated_reissue_changes_only_the_assessment(fitted_project):
    first = certificate()
    old = fitted_project.snapshot().assign_calibrations(
        schedule(first), reason="Initial certificate"
    )
    innovation = Quantity(0, uncertainty=3e-10, name="repeat")
    second = replace(first, version="2", value=1 + 0.6 * (first.value - 1) + innovation)
    revised = old.assign_calibrations(
        schedule(second), replace_existing=True, reason="Revised reference"
    )

    delta = revised.estimate().compare(old.estimate())
    terms = fitted_project.correction_summary
    response = 2 * terms["g"] + 3 * terms["c_dop"]
    assert delta.gravity.nominal.magnitude == 0
    # Only 40% of the original error remains in the difference.
    assert delta.uncertainty_budget.std.magnitude == pytest.approx(
        abs(response) * np.hypot(0.4 * 5e-10, 3e-10), abs=1e-14
    )
    assert old.calibration_assignments.version.unique().tolist() == ["1"]
    assert revised.calibration_assignments.version.unique().tolist() == ["2"]

    # Independently constructed sources with the same label do not cancel.
    independent = old.assign_calibrations(
        schedule(certificate(version="3")), replace_existing=True, reason="New standard"
    )
    change = independent.estimate().compare(old.estimate())
    assert change.uncertainty_budget.std.magnitude == pytest.approx(
        abs(response) * np.sqrt(2) * 5e-10, abs=1e-14
    )


def test_clock_certificate_propagates_through_effective_height(fitted_project):
    base = fitted_project.snapshot().assign_calibrations(
        schedule(certificate()), reason="Check counter"
    )
    profile = VerticalGravityProfile(
        [0, -300], station="A", height_datum="mark", height_range=(0, 1.5)
    )
    transferred = base.transfer(
        height=1.2 * u.m, profile=profile, height_datum="mark", reason="At mark"
    )
    result = transferred.estimate()
    table = result.uncertainty_budget.table().set_index("source")

    # At frequency ratio F the launch offset v²/(2g) is invariant.
    # The effective fall distance uses fixed 9.81 m/s², so its change
    # contributes to the profile difference at the original series height.
    speed = fitted_project.quantity("v0")
    duration = fitted_project.quantity("drop_duration")

    def fall(ratio):
        distance = free_fall_effective_measurement_height(
            speed * ratio, duration / ratio
        )
        return distance.m_as(u.m).reshape(2, 12).mean(axis=1)

    # Differentiate only this small term. A step near the cube root of
    # machine epsilon balances truncation and roundoff in a central difference.
    step = 1e-5
    derivative = (fall(1 + step) - fall(1 - step)) / (2 * step)
    weights = np.array(result.weights).reshape(2, 12).sum(axis=1)
    terms = transferred.project.correction_summary
    response = 2 * terms["g"] + 3 * terms["c_dop"] - 300 * (weights @ derivative)
    assert table.loc["oscillator", "signed"] == pytest.approx(
        response * 5e-10, abs=1e-14
    )


def test_schedules_follow_epochs_and_error_vectors_follow_ids(fitted_project):
    ids = tuple(fitted_project.drop_results.id)
    noise = Quantity(np.zeros(len(ids)) * PRESSURE, uncertainty=np.arange(1, 25))
    common = Quantity(1, uncertainty=1e-9, name="laser")
    first = certificate(parameter="laser_scale", value=common, valid_until=CHANGE)
    second = replace(first, certificate_id="D", valid_from=CHANGE, valid_until=END)
    settings = UncertaintyInputs(
        laser_scale=schedule(first, second), barometer=noise, drop_ids=ids[::-1]
    )
    result = fitted_project.estimate(settings)
    terms = fitted_project.correction_summary
    table = result.uncertainty_budget.table().set_index("source")
    assert table.loc["laser", "signed"] == pytest.approx(
        (terms["g"] + 2 * terms["c_dop"]) * 1e-9, abs=1e-14
    )
    np.testing.assert_array_equal(
        result.pressure.uncertainty.std.magnitude, np.arange(24, 0, -1)
    )

    fitted_project.data = fitted_project.data.iloc[::-1].copy()
    reversed_result = fitted_project.estimate(settings)
    trace = reversed_result.calibration_assignments
    assert tuple(trace.id) == ids[::-1]
    assert trace.certificate_id.tolist() == ["D"] * 12 + ["C"] * 12
    np.testing.assert_array_equal(
        reversed_result.pressure.uncertainty.std.magnitude, np.arange(1, 25)
    )


def test_barometer_and_vacuum_inputs_and_replacement(fitted_project):
    pressure = schedule(
        certificate(
            parameter="barometer",
            value=Quantity(0 * u.Pa, uncertainty=20, name="gauge"),
        )
    )
    beta = schedule(
        certificate(parameter="baro_factor", value=Quantity.exact(0 * FACTOR))
    )
    vacuum = schedule(
        certificate(
            parameter="vacuum_pressure",
            value=Quantity(0 * PRESSURE, name="vacuum gauge"),
        )
    )
    drag = schedule(
        certificate(
            parameter="vacuum_coefficient",
            value=Quantity(0 * FACTOR, uncertainty=2, name="drag"),
        )
    )

    base = fitted_project.snapshot()
    with pytest.raises(ValueError, match="both vacuum"):
        base.assign_calibrations(vacuum, reason="Incomplete")
    revised = base.assign_calibrations(
        pressure, beta, vacuum, drag, reason="Sensor log"
    )
    estimate = revised.estimate()
    assert len(estimate.calibration_assignments) == 4 * 24
    assert "vacuum gauge" in estimate.uncertainty_budget.missing
    assert "baro_factor" not in estimate.uncertainty_budget.missing
    table = estimate.uncertainty_budget.table().set_index("source")
    assert table.loc["gauge", "signed"] == pytest.approx(
        0.3 * (20 * u.Pa).m_as(PRESSURE), abs=1e-15
    )
    # A native vacuum reading of 0.001 is in units of 10⁻⁵ mmHg.
    assert table.loc["drag", "signed"] == pytest.approx(0.001 * 1e-5 * 2, abs=1e-22)

    after = revised.revise_pressure(751 * PRESSURE, reason="Replace readings")
    assert set(after.calibration_assignments.parameter) == {
        "baro_factor",
        "vacuum_pressure",
        "vacuum_coefficient",
    }
    with pytest.raises(ValueError, match="revised input only"):
        after.assign_calibrations(pressure, reason="Would double count")


def test_uncovered_automatic_and_manual_exclusions_fail(fitted_project):
    base = fitted_project.snapshot()
    final_pair = base.drop_review.iloc[-2:]
    assert final_pair.accepted.tolist() == [True, False]
    excluded = base.revise_screening(reject=final_pair.id.iloc[0], reason="Check")
    incomplete = schedule(certificate(valid_until="2025-01-01T00:00:11Z"))

    with pytest.raises(
        ValueError, match=r"No clock_scale calibration for drop.*second"
    ):
        excluded.assign_calibrations(incomplete, reason="Expired")
    assert excluded.calibration_assignments.empty
    assert excluded.parent is base


def test_schedule_validation_and_conflicting_replacements(fitted_project):
    record = certificate()
    with pytest.raises(ValueError, match="at least one"):
        schedule()
    with pytest.raises(TypeError, match="certificates"):
        schedule(None)
    with pytest.raises(ValueError, match="Duplicate"):
        schedule(record, record)
    with pytest.raises(ValueError, match="Overlapping"):
        schedule(record, replace(record, version="2"))
    with pytest.raises(ValueError, match="separate"):
        schedule(record, replace(record, parameter="laser_scale"))
    for field in ("instrument", "configuration"):
        with pytest.raises(ValueError, match="match"):
            schedule(replace(record, **{field: "other"}))

    plan = schedule(record)
    with pytest.raises(ValueError, match="laser_scale"):
        fitted_project.estimate(UncertaintyInputs(laser_scale=plan))
    base = fitted_project.snapshot(UncertaintyInputs(clock_scale=1))
    with pytest.raises(ValueError, match="replace_existing"):
        base.assign_calibrations(plan, reason="Conflicting")
    with pytest.raises(TypeError, match="boolean"):
        base.assign_calibrations(plan, replace_existing="false", reason="Invalid")
    current = base.assign_calibrations(plan, replace_existing=True, reason="Confirmed")
    with pytest.raises(ValueError, match="Duplicate"):
        current.assign_calibrations(
            plan, plan, replace_existing=True, reason="Duplicate"
        )
    changed = replace(
        plan,
        instrument="different",
        certificates=(replace(record, instrument="different"),),
    )
    with pytest.raises(ValueError, match="Changed instrument"):
        current.assign_calibrations(changed, replace_existing=True, reason="Wrong log")
    with pytest.raises(ValueError, match="at least one"):
        current.assign_calibrations(reason="Missing")
    with pytest.raises(TypeError, match="CalibrationSchedule"):
        current.assign_calibrations(record, reason="Wrong type")
    assert current.parent is base
    assert len(current.history) == 2


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"version": " "}, ValueError),
        ({"parameter": "unknown"}, ValueError),
        ({"valid_until": BEGIN}, ValueError),
        ({"valid_from": "NaT"}, ValueError),
        ({"valid_from": "today"}, ValueError),
        ({"valid_from": 123}, TypeError),
        ({"reference": 42}, TypeError),
        ({"value": 1}, TypeError),
        ({"value": Quantity(0)}, ValueError),
        ({"value": Quantity([1])}, ValueError),
        ({"value": Quantity(1 * u.m)}, ValueError),
    ],
)
def test_invalid_certificates(changes, error):
    with pytest.raises(error):
        certificate(**changes)


def test_physical_log_binds_the_component_and_issue(fitted_project):
    from gmeterpy.analysis import AbsoluteOccupation
    from gmeterpy.survey import InstrumentConfiguration, InstrumentHistory

    profile = VerticalGravityProfile(
        [0, -300], station="A", height_datum="mark", height_range=(0, 1.5)
    )
    laser = certificate(
        instrument="laser-7",
        configuration="mode B",
        parameter="laser_scale",
        certificate_id="L",
    )
    other = CalibrationSchedule(
        instrument=laser.instrument,
        configuration=laser.configuration,
        certificates=[laser],
    )
    revised = (
        fitted_project.snapshot()
        .assign_calibrations(schedule(certificate()), other, reason="Counter and laser")
        .transfer(
            height=1.2 * u.m, profile=profile, height_datum="mark", reason="Report"
        )
    )
    visit = AbsoluteOccupation.from_gabl(
        revised,
        point="bolt",
        instrument="AG",
        tide_system="zero tide",
        correction_basis="test",
    )
    config = InstrumentConfiguration(
        name="field",
        valid_from=BEGIN,
        valid_until=END,
        event="deployment",
        label="absolute",
        location="lab",
        reference="log",
        continuity="a",
        calibrations=(
            ("clock_scale", "counter-3", "mode A", "C", "1"),
            ("laser_scale", "laser-7", "mode B", "L", "1"),
        ),
    )
    meter = InstrumentHistory("AG", "GABL", "009", [config])

    assert visit.instrument_configuration(meter) == config
    with pytest.raises(ValueError, match="GABL"):
        visit.instrument_configuration(replace(meter, id="different"))
    wrong = replace(
        config,
        calibrations=(
            ("clock_scale", "counter-4", "mode A", "C", "1"),
            config.calibrations[1],
        ),
    )
    with pytest.raises(ValueError, match="approved"):
        visit.instrument_configuration(replace(meter, configurations=[wrong]))
