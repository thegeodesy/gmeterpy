"""Inspect completed GABL fits independently of the live project."""

import numpy as np
import pandas as pd
import pytest
from thegeodesy import u
from thegeodesy.metrology import QuantityState, SourceRegistry

from gmeterpy.meters.gabl import FittedDrop, GABLFittedState, GABLProject
from gmeterpy.models import VerticalGravityProfile


def test_detached_fit_and_reduction_tables(fitted_project):
    first = ("first", 1, 1)
    profile = VerticalGravityProfile(
        [0, -300], station="A", height_datum="mark", height_range=(0, 1.5)
    )
    project = fitted_project.transfer(
        height=1.2 * u.m, profile=profile, height_datum="mark"
    )
    project.data = project.data.iloc[::-1].copy()
    state = project.fitted_state()
    fit = state.fit_for(first)

    assert isinstance(state, GABLFittedState) and isinstance(fit, FittedDrop)
    assert state.inventory.source.isna().all()
    assert state.settings["gradient"] == 0
    assert state.settings["reject_by"] == ("azimuth", "seance", "series")
    assert state.transfer.target_m == 1.2
    assert not state.drop_review.accepted.iloc[-1]
    assert state.contributions.id.iloc[-1] == first
    assert state.contributions.time.duplicated().sum() == 12
    assert state.units["g"] == u.uGal
    assert tuple(state.corrections) == tuple(project.corrections)
    assert fit.results["g0"] == project.data.g.iloc[-1]
    assert fit.params[1] * 1e8 == fit.results["g0"]
    assert fit.covariance[1, 1] == pytest.approx((fit.bse[1]) ** 2, rel=1e-14, abs=0)
    pd.testing.assert_frame_equal(state.group_means, project.group_means)
    pd.testing.assert_frame_equal(state.occupation.final, project.occupation.final)
    pd.testing.assert_frame_equal(state.contributions, project.drop_contributions)
    with pytest.raises(KeyError):
        state.fit_for(("unknown", 1, 1))

    fit.time[0] = 10
    fit.metadata["station"] = "B"
    state.column_metadata["c_dop"]["schema"] = "other"
    state.occupation.final["g_result"] = 1.0
    state.data["g"] = 2.0
    assert project.fit_for(first).model.time[0] == 0
    assert project.fit_for(first).model._meta["station"] == "A"
    assert project.metadata("c_dop")["schema"] == "est"
    assert project.gravity.magnitude != 1
    assert project.data.g.iloc[-1] != 2


def test_split_keeps_global_fit_positions_and_review(fitted_project):
    project = fitted_project.revise_screening(
        reject=("second", 1, 2), reason="vibration"
    )
    part = project.split("seance")[1].reprocess()
    state = part.fitted_state()

    assert state.source_id == project.fitted_state().source_id
    assert state.fit_count == 24
    assert [item.position for item in state.fits] == list(range(12, 24))
    assert state.drop_review.explanation.iloc[1] == "vibration"
    np.testing.assert_array_equal(state.data._drop_index, np.arange(12))


def test_state_requires_consistent_completed_fits(fitted_project):
    with pytest.raises(RuntimeError, match="fitted"):
        GABLProject().fitted_state()
    table = fitted_project.data.drop(columns=["_drop_index"])
    with pytest.raises(RuntimeError, match="fitted"):
        GABLProject(data=table, corrections={}).reprocess().fitted_state()

    fitted_project.data["z0"] += 0.01
    with pytest.raises(ValueError, match="z0"):
        fitted_project.fitted_state()


def test_capture_does_not_run_custom_provider(fitted_project):
    calls = []

    def offset():
        calls.append(1)
        return 0.5 * u.uGal

    fitted_project.set_correction("c_custom", offset)
    state = fitted_project.reprocess().fitted_state()

    assert calls == [1]
    assert state.corrections["c_custom"]["kind"] == "custom"
    assert state.contributions.c_custom.eq(0.5).all()


def test_gabl_estimates_keep_input_roles_and_original_fit_columns(fitted_project):
    profile = VerticalGravityProfile(
        [0, -300], station="A", height_datum="mark", height_range=(0, 1.5)
    )
    full = fitted_project.transfer(
        height=1.2 * u.m, profile=profile, height_datum="mark"
    )
    part = full.split("seance")[1].reprocess()
    sources = SourceRegistry()
    saved = QuantityState.capture(part.estimate().drop_gravity).restore(sources)
    estimate = full.estimate()
    restored = QuantityState.capture(estimate.drop_gravity).restore(sources)

    position = estimate.drop_ids.index(part.estimate().drop_ids[0])
    assert saved.uncertainty.missing
    assert (saved[0] - restored[position]).uncertainty.std.magnitude == 0
    assert (saved[0] - restored[position + 1]).uncertainty.missing
    assert (restored - estimate.drop_gravity).mean().uncertainty.std.magnitude == 0


def test_preserve_fit_basis_without_another_factorization(fitted_project, monkeypatch):
    state = fitted_project.fitted_state()
    before = fitted_project.estimate()
    for record, basis in zip(fitted_project._drops, state.fit_basis, strict=True):
        record._gabl_basis = basis.copy()

    def forbidden(*args):
        pytest.fail("A restored fit already has an uncertainty basis")

    monkeypatch.setattr(np.linalg, "eigh", forbidden)
    after = fitted_project.reprocess().estimate()
    assert after.compare(before).uncertainty_budget.std.magnitude == 0

    state.fit_basis[0] *= 2
    with pytest.raises(ValueError, match="basis"):
        state._validate()


def test_sparse_responses_keep_their_accumulation_order(fitted_project):
    gravity = fitted_project.estimate().gravity
    state = QuantityState.capture(gravity)
    restored = state.restore()

    for effect, original in zip(state.effects, gravity.responses.values(), strict=True):
        np.testing.assert_array_equal(effect.indices, original.indices)
        np.testing.assert_array_equal(effect.data, original.data)
    assert restored.uncertainty.known_std == gravity.uncertainty.known_std
