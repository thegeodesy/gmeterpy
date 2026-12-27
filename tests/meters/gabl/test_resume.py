"""Continue reviewed occupations with the original shared measurements."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import gmeterpy.units as u
from gmeterpy import Quantity
from gmeterpy.meters.freefall import FreeFallDrop
from gmeterpy.meters.gabl import (
    CalibrationCertificate,
    CalibrationSchedule,
    GABLFittedState,
    GABLProject,
    GABLRevision,
    PressureSeries,
    UncertaintyInputs,
    _archive,
)
from gmeterpy.models import VerticalGravityProfile
from gmeterpy.uncertainty import SourceRegistry

PRESSURE = u.cds.mmHg
KEY = ("first", 1, 2)


def _pair(project):
    profile = VerticalGravityProfile(
        [0, -300, 10], station="A", height_datum="mark", height_range=(0, 1.5)
    )
    target = project.transfer(height=1.2 * u.m, profile=profile, height_datum="mark")
    inputs = UncertaintyInputs(
        setup_errors=Quantity(0 * u.mm, uncertainty=1),
        profile_errors=Quantity([0, 0] * u.uGal, covariance=[[1.0, -0.2], [-0.2, 0.4]]),
        laser_scale=Quantity(1.0, uncertainty=1e-10),
        baro_factor=Quantity(0 * u.uGal / PRESSURE, uncertainty=0.01),
        corrections={
            "c_polar": Quantity(0 * u.uGal, uncertainty=0.02),
            "c_vac": Quantity(0 * u.uGal, uncertainty=0.01),
        },
    )
    root = target.snapshot(inputs)
    offset = Quantity(0 * PRESSURE, uncertainty=0.3, name="gauge")
    pressure = PressureSeries(
        project.time[[0, 6, -1]].tai,
        Quantity([750.0, 750.2, 750.1] * PRESSURE, uncertainty=0.1) + offset,
        sample_ids=["a", "b", "c"],
        reference="recorder",
    )
    weather = root.revise_pressure(pressure, max_gap=10 * u.s, reason="External sensor")
    ratio = Quantity(1.0, uncertainty=5e-10, name="clock")
    cert = CalibrationCertificate(
        instrument="F1",
        configuration="A",
        parameter="clock_scale",
        certificate_id="C",
        version="1",
        valid_from="2025-01-01",
        valid_until="2025-01-02",
        value=ratio,
    )
    schedule = CalibrationSchedule(
        instrument="F1", configuration="A", certificates=[cert]
    )
    old = weather.assign_calibrations(schedule, reason="Startup log")
    issued = replace(
        cert, version="2", value=ratio + Quantity(0.0, uncertainty=3e-10, name="issue")
    )
    trial = old.assign_calibrations(
        replace(schedule, certificates=[issued]),
        replace_existing=True,
        reason="New issue",
    )
    return old, trial.revise_screening(reject=KEY, reason="Inspect motion")


@pytest.mark.parametrize("reverse", [True, False])
def test_independent_revisions_and_continued_review(
    fitted_project, tmp_path, monkeypatch, reverse
):
    before, after = _pair(fitted_project)
    expected = after.estimate().compare(before.estimate())
    first, second = tmp_path / "first", tmp_path / "second"
    before.save(first)
    after.save(second)

    def forbidden(*args, **kwargs):
        pytest.fail("Reading a revision cannot run a model or reduction")

    sources = SourceRegistry()
    paths = [second, first] if reverse else [first, second]
    with monkeypatch.context() as patch:
        for cls, name in (
            (GABLProject, "load"),
            (FreeFallDrop, "fit"),
            (GABLProject, "_evaluate_model"),
            (GABLProject, "estimate"),
            (GABLProject, "reprocess"),
            (PressureSeries, "_align"),
        ):
            patch.setattr(cls, name, forbidden)
        revisions = [GABLRevision.load(path, sources=sources) for path in paths]
        old, new = revisions[::-1] if reverse else revisions
        result = new.estimate().compare(old.estimate())
        assert new.history == after.history
        assert new.parent.parent.record.id == old.record.id
        assert result.gravity.nominal == expected.gravity.nominal
        assert result.uncertainty_budget.std == expected.uncertainty_budget.std
        cross = result.after.gravity.covariance(result.before.gravity)
        assert cross == expected.after.gravity.covariance(expected.before.gravity)
        pd.testing.assert_frame_equal(
            result.drop_changes, expected.drop_changes, check_exact=True
        )
        pd.testing.assert_frame_equal(new.decision_history, after.decision_history)
        pd.testing.assert_frame_equal(
            new.calibration_assignments, after.calibration_assignments
        )
        pd.testing.assert_frame_equal(
            new.project.pressure_alignment,
            after.project.pressure_alignment,
            check_exact=True,
        )
        assert new.project.pressure_series.time.scale == "tai"
        assert new.inputs.clock_scale.certificates[0].version == "2"
        assert old.inputs.clock_scale.certificates[0].version == "1"

    with pytest.raises(ValueError, match="unchanged"):
        new.revise_screening(reject=KEY, reason="Already rejected")
    assert new.history == after.history
    back = new.revise_screening(reinstate=KEY, reason="Reinstate")
    assert back.parent is new
    assert back.record.added == (KEY,)
    assert back.gravity == old.gravity
    assert (
        back.estimate().compare(new.parent.estimate()).uncertainty_budget.std.value == 0
    )
    assert back.estimate().compare(
        old.estimate()
    ).uncertainty_budget.std.value == pytest.approx(0.5886, abs=1e-5)
    back.save(second, overwrite=True)
    again = GABLRevision.load(second, sources=sources)
    assert again.history == back.history
    assert again.estimate().compare(back.estimate()).uncertainty_budget.std.value == 0
    higher = again.transfer(height=1.3 * u.m, reason="New reporting level")
    assert higher.gravity == back.transfer(height=1.3 * u.m, reason="Compare").gravity


def test_resumed_pressure_reuses_original_correlation(tmp_path, fitted_project):
    before, _ = _pair(fitted_project)
    path = tmp_path / "review"
    before.save(path)
    restored = GABLRevision.load(path)
    pressure = restored.estimate().pressure
    delta = Quantity(0 * PRESSURE, uncertainty=0.2)
    child = restored.revise_pressure(pressure + delta, reason="Offset test")

    assert child.gravity == before.gravity
    change = child.estimate().compare(before.estimate())
    assert change.uncertainty_budget.std.value == pytest.approx(0.06, abs=1e-15)
    assert child.project.pressure_alignment is None
    assert restored.project.pressure_series.reference == "recorder"
    assert before.decision_history.empty
    assert child.parent is restored


def test_split_missing_terms_and_reordered_drops(tmp_path, fitted_project):
    fitted_project.data = fitted_project.data.iloc[::-1].copy()
    current = fitted_project.split("seance")[1].reprocess().snapshot()
    path = tmp_path / "split"
    current.save(path)
    restored = GABLRevision.load(path)
    repeated = restored.reprocess(reason="Repeat selection")

    assert (
        restored.estimate().uncertainty_budget.missing
        == current.estimate().uncertainty_budget.missing
    )
    assert (
        repeated.estimate().compare(current.estimate()).uncertainty_budget.std.value
        == 0
    )
    key = current.drop_review.id.iloc[0]
    original = current.project.fit_for(key)
    fit = restored.project.fit_for(key)
    np.testing.assert_array_equal(fit.stats_results.resid, original.stats_results.resid)
    fit.model.time[0] = 14.0
    assert restored.project.fit_for(key).model.time[0] == 0


def test_custom_provider_preserves_values_and_refuses_dependent_edit(
    tmp_path, fitted_project
):
    def extra(pressure):
        return pressure * (0.1 * u.uGal / PRESSURE)

    fitted_project.set_correction("c_extra", extra, pressure="pres")
    before = fitted_project.reprocess().snapshot()
    path = tmp_path / "custom"
    before.save(path)
    restored = GABLRevision.load(path)

    assert restored.gravity == before.gravity
    assert restored.reprocess(reason="Check").gravity == before.gravity
    with pytest.raises(ValueError, match="custom provider"):
        restored.revise_pressure(751 * PRESSURE, reason="Change")
    assert restored.history == before.history


def test_broken_history_and_wrong_document_type(tmp_path, fitted_project):
    path = tmp_path / "broken"
    trial = fitted_project.snapshot().revise_screening(reject=KEY, reason="Test")
    trial.save(path)
    with pytest.raises(ValueError, match="fitted"):
        GABLFittedState.load(path)
    fits, basis, chain = _archive.load(path, "revision")
    chain[-1]["record"] = replace(trial.record, parent_id=None)
    _archive.save(path, "revision", (fits, basis, chain), overwrite=True)
    with pytest.raises(ValueError, match="history"):
        GABLRevision.load(path)
    chain[-1]["record"] = replace(trial.record, operation="unknown")
    _archive.save(path, "revision", (fits, basis, chain), overwrite=True)
    with pytest.raises(ValueError, match="history"):
        GABLRevision.load(path)
    chain[-1]["record"] = trial.record
    chain[-1]["estimate"] = None
    _archive.save(path, "revision", (fits, basis, chain), overwrite=True)
    with pytest.raises(ValueError, match="estimate"):
        GABLRevision.load(path)
    del chain[-1]["reviews"]
    _archive.save(path, "revision", (fits, basis, chain), overwrite=True)
    with pytest.raises(ValueError, match="history"):
        GABLRevision.load(path)
    fitted_project.fitted_state().save(path, overwrite=True)
    with pytest.raises(ValueError, match="revision"):
        GABLRevision.load(path)
