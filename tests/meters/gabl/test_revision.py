"""Reduction history, isolation and source identity for GABL trials."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.meters.gabl import (
    GABLProject,
    GABLRevision,
    RevisionRecord,
    UncertaintyInputs,
)
from gmeterpy.models import VerticalGravityProfile

KEY = ("first", 1, 2)
BAD = ("first", 1, 12)
MMHG = u.mmHg


def test_snapshot_detaches_caller_data_and_result_views(fitted_project):
    project = fitted_project
    terms = {"c_polar": Quantity(0 * u.uGal, uncertainty=0.3, name="pole")}
    inputs = UncertaintyInputs(corrections=terms)
    project.meta["notes"] = ["field"]
    base = project.snapshot(inputs, reason="Morning occupation")
    before = base.drop_review
    gravity = project.gravity
    std = base.estimate().uncertainty_budget.known_std
    assert isinstance(base, GABLRevision)
    assert isinstance(base.record, RevisionRecord)
    assert base.parent is None and base.record.parent_id is None
    assert base.record.accepted == 21
    assert base.history == (base.record,)
    assert base.decision_history.empty

    terms.clear()
    project.meta["notes"].append("later")
    project.occupation.final["g_result"] = 0.0
    project.data["accepted"] = False
    base.inputs.corrections.clear()
    base.project.data["accepted"] = True
    base.project.meta["notes"].clear()
    base.estimate().statistical_error[...] = 0 * u.uGal
    base.drop_review["accepted"] = False

    assert base.gravity == gravity
    assert base.project.gravity == gravity
    assert base.project.meta["notes"] == ["field"]
    pd.testing.assert_frame_equal(before, base.drop_review)
    assert set(base.inputs.corrections) == {"c_polar"}
    assert base.estimate().statistical_error.magnitude > 0
    assert base.estimate().uncertainty_budget.known_std == std
    with pytest.raises(FrozenInstanceError):
        base.record.reason = "changed"
    with pytest.raises(FrozenInstanceError):
        base.parent = base


def test_siblings_reversals_and_recorded_operator_reasons(fitted_project):
    base = fitted_project.snapshot()
    first = base.revise_screening(reject=KEY, reason="Impact")
    second = base.reprocess(sigma=4, reason="Compare clipping")
    back = first.revise_screening(reinstate=KEY, reason="Undo impact test")

    assert first.parent is second.parent is base
    assert first.record.parent_id == base.record.id
    assert first.record.id != second.record.id
    assert first.record.removed == (KEY,)
    assert second.record.added == (BAD, ("second", 1, 12))
    assert back.record.added == (KEY,)
    assert back.history == (base.record, first.record, back.record)
    assert second.decision_history.empty
    assert back.decision_history.accepted.tolist() == [False, True]
    assert back.decision_history.reason.tolist() == ["Impact", "Undo impact test"]
    assert back.decision_history.revision_id.tolist() == [
        first.record.id,
        back.record.id,
    ]
    back.decision_history["reason"] = "edited"
    assert first.decision_history.reason.item() == "Impact"
    assert back.gravity == base.gravity
    assert (
        back.estimate().compare(base.estimate()).uncertainty_budget.std.magnitude == 0
    )

    existing = first.project.snapshot()
    assert existing.decision_history.reason.item() == "Impact"
    assert existing.decision_history.revision_id.item() == existing.record.id


def test_failed_revisions_do_not_record_children(fitted_project):
    base = fitted_project.snapshot()
    with pytest.raises(ValueError, match="reason"):
        base.reprocess(reason=" ")
    with pytest.raises(ValueError, match="unchanged"):
        base.revise_screening(reject=BAD, reason="Review")
    with pytest.raises(ValueError, match="nominal"):
        base.with_uncertainties(UncertaintyInputs(clock_scale=2), reason="Invalid")
    with pytest.raises(RuntimeError, match="Process"):
        GABLProject().snapshot()
    assert base.history == (base.record,)
    assert base.gravity == fitted_project.gravity


def test_pressure_inherits_only_unreplaced_sources(fitted_project):
    inputs = UncertaintyInputs(
        barometer=Quantity(0 * MMHG, uncertainty=0.2, name="sensor"),
        baro_factor=Quantity(0 * u.uGal / MMHG, uncertainty=0.01, name="coefficient"),
    )
    base = fitted_project.snapshot(inputs)
    reading = base.estimate().pressure
    revised = base.revise_pressure(
        reading + Quantity(0 * MMHG, uncertainty=0.1, name="additional offset"),
        reason="Assess common offset",
    )
    assert revised.inputs.barometer is None
    assert revised.inputs.baro_factor is not None
    assert revised.gravity == base.gravity
    assert revised.estimate().compare(
        base.estimate()
    ).uncertainty_budget.std.magnitude == pytest.approx(0.03, abs=1e-15)

    other = base.revise_pressure(
        baro_factor=0.4 * u.uGal / MMHG, reason="Alternative coefficient"
    )
    assert other.inputs.barometer is not None
    assert other.inputs.baro_factor is None
    report = (
        other.estimate()
        .compare(base.estimate())
        .uncertainty_budget.table()
        .set_index("source")
    )
    assert report.loc["sensor", "signed"] == pytest.approx(0.02, abs=1e-15)
    assert report.loc["coefficient", "std"] > 0


def test_profile_replacement_does_not_reuse_calibration_by_degree(fitted_project):
    profile = VerticalGravityProfile(
        [0, -300], station="A", height_datum="mark", height_range=(0, 1.5)
    )
    base = fitted_project.snapshot()
    target = base.transfer(
        height=1.2 * u.m, profile=profile, height_datum="mark", reason="Survey mark"
    )
    inputs = replace(
        target.inputs,
        profile_errors=Quantity([0] * u.uGal, uncertainty=2, name="survey"),
        target_error=Quantity(0 * u.mm, uncertainty=1, name="target"),
        setup_errors=0 * u.mm,
    )
    assessed = target.with_uncertainties(inputs, reason="Use survey certificate")
    higher = assessed.transfer(height=1.3 * u.m, reason="Common level")
    assert higher.record.reference_height_m == 1.3
    assert (
        assessed.inputs.target_error is not None and higher.inputs.target_error is None
    )
    # A common slope acts over the 0.1 m difference, plus 1 mm on the old target.
    delta = higher.estimate().compare(assessed.estimate())
    assert delta.uncertainty_budget.std.magnitude == pytest.approx(
        np.hypot(0.2, 0.3), abs=1e-14
    )
    replacement = replace(profile, coefficients=(0, -310))
    new = assessed.transfer(height=1.2 * u.m, profile=replacement, reason="New survey")
    assert "vertical profile" in new.estimate().uncertainty_budget.missing
    assert "vertical profile" not in assessed.estimate().uncertainty_budget.missing


def test_snapshot_of_reviewed_table_without_trajectory_covariance(fitted_project):
    table = fitted_project.data.drop(columns=["_drop_index"]).copy()
    project = GABLProject(data=table, corrections={}).reprocess()
    base = project.snapshot()
    trial = base.revise_screening(reject=KEY, reason="Test")
    assert trial.record.accepted == base.record.accepted - 1
    with pytest.raises(RuntimeError, match="zero-gradient"):
        trial.estimate()
