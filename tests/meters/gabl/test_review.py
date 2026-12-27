"""Physical drop IDs and manual decisions across GABL reductions."""

import numpy as np
import pandas as pd
import pytest
from astropy import units as u

from gmeterpy.meters.gabl import GABLProject
from gmeterpy.models import VerticalGravityProfile

GOOD = ("first", 1, 2)
OUTLIER = ("first", 1, 12)
EXCLUDED = ("first", 1, 1)


def test_review_reinstates_sigma_and_reverses_without_rescreening(fitted_project):
    project = fitted_project
    before = project.drop_review
    assert before.initial_reason.value_counts().to_dict() == {
        "accepted": 21,
        "prior exclusion": 1,
        "sigma": 2,
    }
    assert before.time.iloc[0] == before.time.iloc[1]
    trial = project.revise_screening(
        reject=[GOOD], reinstate=[OUTLIER], reason="Inspect residuals"
    )
    rows = trial.drop_review
    expected = before.accepted.copy()
    expected.iloc[[1, 11]] = [False, True]
    pd.testing.assert_series_equal(rows.accepted, expected)
    pd.testing.assert_series_equal(rows.initial_accepted, before.initial_accepted)
    assert rows.reason.iloc[[1, 11]].tolist() == ["rejected", "reinstated"]
    assert rows.explanation.iloc[1] == "Inspect residuals"
    assert rows.weight.iloc[1] == 0 and rows.weight.iloc[11] > 0
    assert trial.fit_for(OUTLIER).model._meta["accepted"] is True
    assert project.fit_for(OUTLIER).model._meta["accepted"] is False
    assert trial.gravity != project.gravity

    restored = trial.revise_screening(
        reinstate=GOOD, reject=OUTLIER, reason="Undo trial"
    )
    pd.testing.assert_frame_equal(
        restored.drop_contributions, project.drop_contributions, check_exact=True
    )
    pd.testing.assert_series_equal(restored.drop_review.reason, before.reason)
    assert (
        restored.estimate().compare(project.estimate()).uncertainty_budget.std.value
        == 0
    )
    rows["accepted"] = True
    pd.testing.assert_frame_equal(project.drop_review, before)
    assert not trial.drop_review.accepted.all()


def test_review_by_id_through_transfer_pressure_and_split(fitted_project):
    profile = VerticalGravityProfile(
        (0, -300), station="A", height_datum="mark", height_range=(0.0, 1.5)
    )
    project = fitted_project.transfer(
        height=1.2 * u.m, profile=profile, height_datum="mark"
    )
    project.data = project.data.iloc[::-1].copy()
    trial = project.revise_screening(
        reject=GOOD, reinstate=EXCLUDED, reason="Field log"
    )
    revised = trial.revise_pressure(751 * u.cds.mmHg)
    assert revised.reference_height == 1.2 * u.m
    for result in (trial, revised, revised.reprocess()):
        assert result.drop_review.query("reason=='rejected'").id.tolist() == [GOOD]
        assert result.drop_review.query("reason=='reinstated'").id.tolist() == [
            EXCLUDED
        ]

    first, second = revised.split("seance")
    assert first.reprocess().drop_review.explanation.ne("").sum() == 2
    assert not second.reprocess().drop_review.explanation.ne("").any()


def test_rescreening_conflict_is_atomic(fitted_project):
    reviewed = fitted_project.revise_screening(
        reinstate=OUTLIER, reason="Timing verified"
    )
    before = reviewed.drop_review
    gravity = reviewed.gravity
    with pytest.raises(ValueError, match="unchanged"):
        reviewed.reprocess(sigma=4)
    pd.testing.assert_frame_equal(reviewed.drop_review, before)
    assert reviewed.gravity == gravity
    assert reviewed.reprocess().gravity == gravity


def test_invalid_reviews_leave_original_result_intact(fitted_project):
    project = fitted_project
    before = project.drop_contributions
    with pytest.raises(RuntimeError, match="Process"):
        GABLProject().revise_screening(reject=GOOD, reason="Trial")
    for request in [
        {},
        dict(reject=[GOOD, GOOD]),
        dict(reject=GOOD, reinstate=GOOD),
        dict(reinstate=GOOD),
        dict(reject=EXCLUDED),
        dict(reject=["first"]),
        dict(reject=[("unknown", 1, 2)]),
    ]:
        with pytest.raises(ValueError):
            project.revise_screening(**request, reason="Review")
    with pytest.raises(ValueError, match="reason"):
        project.revise_screening(reject=GOOD, reason=" ")
    with pytest.raises(ValueError, match="only one accepted"):
        project.revise_screening(
            reject=[("first", 1, n) for n in range(2, 11)], reason="Trial"
        )
    pd.testing.assert_frame_equal(project.drop_contributions, before, check_exact=True)

    bias = np.zeros(len(before))
    bias[1] = np.nan
    project.set_correction("c_test", bias)
    project.reprocess()
    assert project.drop_review.initial_reason.iloc[1] == "nonfinite"
    with pytest.raises(ValueError, match="nonfinite"):
        project.revise_screening(reinstate=GOOD, reason="Check")
