"""Absolute observations from transferred fits and independent reports."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from thegeodesy import u
from thegeodesy.metrology import Quantity, QuantityState, SourceRegistry

from gmeterpy.analysis import AbsoluteOccupation, Occupations
from gmeterpy.meters.freefall import FreeFallDrop
from gmeterpy.meters.gabl import GABLProject, GABLRevision, UncertaintyInputs
from gmeterpy.models import Measurement, VerticalGravityProfile

CONVENTIONS = dict(
    point="bolt", instrument="M1", tide_system="zero tide", correction_basis="survey"
)


def report(**kwargs):
    fields = dict(
        station="A",
        start="2025-01-01T01:00:00.000000012+01:00",
        end="2025-01-01T02:00",
        height=130 * u.cm,
        height_datum="mark",
        gravity=981 * u.Gal,
        acquisition_id="day-1",
        reference="station report",
        **CONVENTIONS,
    )
    return AbsoluteOccupation(**(fields | kwargs))


def test_supplied_observation_preserves_measurement_semantics():
    value = report(statistical_error=0.002 * u.mGal)
    assert value.start == pd.Timestamp("2025-01-01T00:00:00.000000012Z")
    assert value.end == pd.Timestamp("2025-01-01T02:00Z")
    assert value.height == 1.3 * u.m
    assert value.gravity.nominal == 981000000 * u.uGal
    # Allow binary64 rounding in the mGal to µGal scale factor.
    assert value.statistical_error.m_as(u.uGal) == pytest.approx(2, abs=1e-15)
    assert value.gravity.uncertainty.missing == ("reported gravity",)
    assert value.revision is None and value.observation_ids == ()

    shared = Quantity(981000 * u.mGal, uncertainty=0.002)
    a = report(gravity=shared, statistical_error=3 * u.uGal)
    b = report(gravity=shared, start=a.end, acquisition_id="day-2")
    assert a.gravity.uncertainty.std.magnitude == pytest.approx(2)
    assert a.gravity.covariance(b.gravity).m_as(u.uGal**2) == pytest.approx(4)
    assert (a.gravity - b.gravity).uncertainty.std.magnitude == 0


def test_tide_system_checks_provider_metadata(fitted_project):
    profile = VerticalGravityProfile(
        [0, -300], station="A", height_datum="mark", height_range=(0.0, 1.5)
    )
    tide = np.zeros(len(fitted_project.data)) * u.uGal
    tide = Measurement(tide, {"tide_system": "zero-tide"})
    fitted_project.set_correction("c_tide", tide)
    level = fitted_project.reprocess().transfer(
        height=1.3 * u.m, profile=profile, height_datum="mark"
    )
    revision = level.snapshot()

    assert revision.tide_system == "zero-tide"
    assert (
        AbsoluteOccupation.from_gabl(revision, **CONVENTIONS).tide_system == "zero-tide"
    )
    with pytest.raises(ValueError, match="Tide system"):
        AbsoluteOccupation.from_gabl(
            revision, **(CONVENTIONS | {"tide_system": "mean tide"})
        )


def test_gabl_observation_uses_original_provenance_and_full_interval(
    fitted_project, tmp_path
):
    with pytest.raises(ValueError, match="reporting height"):
        AbsoluteOccupation.from_gabl(fitted_project.snapshot(), **CONVENTIONS)
    profile = VerticalGravityProfile(
        [0, -300], station="A", height_datum="mark", height_range=(0.0, 1.5)
    )
    level = fitted_project.transfer(
        height=1.3 * u.m, profile=profile, height_datum="mark"
    )
    visit = level.snapshot(
        UncertaintyInputs(clock_scale=Quantity(1.0, uncertainty=1e-9))
    )
    path = tmp_path / "visit"
    visit.save(path)
    revision = GABLRevision.load(path)

    observation = AbsoluteOccupation.from_gabl(revision, **CONVENTIONS)

    assert observation.revision is revision
    assert observation.reference == str(visit.record.id)
    assert observation.acquisition_id == visit.acquisition.id
    assert observation.observation_ids == visit.acquisition.observation_ids
    assert observation.station == "A" and observation.height_datum == "mark"
    assert observation.start == fitted_project.data.index.min().tz_localize("UTC")
    assert observation.end == fitted_project.data.index.max().tz_localize("UTC")
    assert observation.height == 1.3 * u.m
    assert observation.gravity.nominal == level.gravity
    result = visit.estimate()
    assert observation.statistical_error == result.statistical_error
    assert observation.gravity.uncertainty.table().equals(
        result.uncertainty_budget.table()
    )
    assert (observation.gravity - result.gravity).uncertainty.std.magnitude == 0


@pytest.mark.parametrize(
    "change",
    [
        dict(station=" "),
        dict(point=None),
        dict(instrument=""),
        dict(reference=None),
        dict(tide_system=""),
        dict(correction_basis=" "),
        dict(height_datum=" "),
        dict(acquisition_id=""),
        dict(observation_ids="key"),
        dict(observation_ids=[" "]),
        dict(observation_ids=["x", "x"]),
        dict(start="2025-01-01T00:00:00.1234567891"),
        dict(start="today"),
        dict(end="2024-01-01"),
        dict(start=pd.NaT),
        dict(end=42),
        dict(height=1.3),
        dict(height=np.nan * u.m),
        dict(height=2 * u.s),
        dict(gravity=[1] * u.uGal),
        dict(gravity=Quantity([1] * u.uGal, uncertainty=1)),
        dict(gravity=np.inf * u.uGal),
        dict(gravity=1 * u.m),
        dict(statistical_error=1),
        dict(statistical_error=-2 * u.uGal),
    ],
)
def test_invalid_inputs(change):
    with pytest.raises((ValueError, TypeError)):
        replace(report(), **change)


def test_visits_keep_order_scatter_and_controlled_covariance():
    shared = Quantity(0 * u.uGal, uncertainty=2, name="zero")
    a = report(gravity=Quantity(10 * u.uGal, uncertainty=1) + shared)
    b = report(
        gravity=Quantity(12 * u.uGal, uncertainty=1) + shared,
        acquisition_id="day2",
        instrument="M2",
        height=1.3 * u.m,
    )
    rows = {"second": b, "first": a}
    visits = Occupations(rows)
    rows.clear()

    assert list(visits) == ["second", "first"]
    assert visits["first"] is a
    np.testing.assert_array_equal(visits.gravity.nominal.magnitude, [12, 10])
    np.testing.assert_array_equal(
        visits.gravity.covariance(visits.gravity).magnitude, [[5, 4], [4, 5]]
    )
    frame = visits.table
    assert list(frame.index) == list(visits)
    assert frame.statistical_error_ugal.isna().all()
    assert (frame.std_ugal == np.sqrt(5)).all()
    frame.loc["first", "gravity_ugal"] = 0
    assert visits.table.loc["first", "gravity_ugal"] == 10

    incomplete = Occupations({"first": a, "other": report(acquisition_id="other")})
    assert incomplete.table.loc["other", "missing"] == ("reported gravity",)
    assert pd.isna(incomplete.table.loc["other", "std_ugal"])
    assert incomplete.table.loc["other", "known_std_ugal"] == 0


def test_overlapping_subsets_and_revisions_cannot_be_separate_visits(fitted_project):
    profile = VerticalGravityProfile(
        [0, -300], station="A", height_datum="mark", height_range=(0.0, 1.5)
    )
    target = fitted_project.transfer(
        height=1.3 * u.m, profile=profile, height_datum="mark"
    )
    start = target.snapshot()
    changed = start.revise_screening(reject=("first", 1, 2), reason="Check")
    a = AbsoluteOccupation.from_gabl(start, **CONVENTIONS)
    b = AbsoluteOccupation.from_gabl(changed, **CONVENTIONS)

    with pytest.raises(ValueError, match="Reused acquisition"):
        Occupations({"original": a, "reviewed": b})
    subset = target.split("seance")[0].reprocess().snapshot()
    part = AbsoluteOccupation.from_gabl(subset, **CONVENTIONS)
    with pytest.raises(ValueError, match="Reused observation"):
        Occupations({"part": part, "whole": a})
    excluded = a.observation_ids[0]
    with pytest.raises(ValueError, match="Reused observation"):
        Occupations({"original": a, "report": report(observation_ids=[excluded])})


@pytest.mark.parametrize(
    "change",
    [
        dict(station="B"),
        dict(point="second"),
        dict(height_datum="floor"),
        dict(height=1.300001 * u.m),
        dict(tide_system="mean-tide"),
        dict(correction_basis="other"),
    ],
)
def test_mismatched_comparison_basis(change):
    other = report(acquisition_id="second", **change)
    with pytest.raises(ValueError):
        Occupations({"first": report(), "second": other})


def test_invalid_visit_identifiers_and_types():
    for invalid in ([], {}, {"": report()}, {" visit": report()}, {"visit": None}):
        with pytest.raises((TypeError, ValueError)):
            Occupations(invalid)


def small_visit(count, day, common, *, variable=False):
    t = np.linspace(0, 0.2, 81)
    rng = np.random.default_rng(day)
    drops = []
    for i in range(count):
        g = 9.81 + i * 1e-7
        distance = 0.4 * t + 0.5 * g * t**2 + rng.normal(0, 1e-10, len(t))
        meta = dict(
            time=pd.Timestamp(2025, 1, day, 8, i),
            station="A",
            seance="first",
            series=1,
            nn=i + 1,
            azimuth="n",
            meter_height=1.0,
            lat=48,
            lon=15,
            height=250,
            xp=0.0,
            yp=0.0,
            pres=750,
            baro_factor=0.3,
            temp=20,
            vac=0.001,
            aero_coeff=5,
            accepted=True,
        )
        drops.append(FreeFallDrop(t, distance, meta=meta))
    project = GABLProject(drops)
    project.proc_drops(progress=False, light_sampling="est")
    profile = VerticalGravityProfile(
        [0, -300], station="A", height_datum="mark", height_range=(0.0, 1.5)
    )
    level = project.reprocess().transfer(
        height=1.3 * u.m, profile=profile, height_datum="mark"
    )
    factors = np.ones(count)
    if variable:
        factors[0] += 64 * np.finfo(float).eps
    settings = UncertaintyInputs(
        laser_scale=1,
        clock_scale=1,
        barometer=0 * u.mmHg,
        baro_factor=0 * u.uGal / u.mmHg,
        setup_errors=0 * u.m,
        profile_errors=[0] * u.uGal,
        drop_ids=tuple(level.drop_review.id),
        corrections={"c_polar": common * factors, "c_vac": 0 * u.uGal},
    )
    return AbsoluteOccupation.from_gabl(level.snapshot(settings), **CONVENTIONS)


def test_common_unknown_crosses_independent_fits_with_unequal_drop_counts():
    shared = Quantity(0 * u.uGal, name="reference")
    a = small_visit(3, 1, shared)
    b = small_visit(7, 2, shared)
    visits = Occupations({"a": a, "b": b})

    assert a.revision.record.accepted == 3
    assert b.revision.record.accepted == 7
    assert b.revision.replay().matches
    assert a.gravity.uncertainty.missing == ("reference",)
    assert visits.difference("a", "b").uncertainty.missing == ()
    assert visits.differences().covariance().magnitude.item() > 0
    assert visits.source_table("a", "b").set_index("source").loc["reference", "cancels"]

    for other in (
        small_visit(7, 2, shared, variable=True),
        small_visit(7, 2, Quantity(0 * u.uGal, name="reference")),
    ):
        delta = Occupations({"a": a, "b": other}).difference("a", "b")
        assert "reference" in delta.uncertainty.missing


def test_saved_report_preserves_missing_terms_and_mixed_sources(tmp_path):
    shared = Quantity(0 * u.uGal, uncertainty=2, name="reference")
    fitted = small_visit(4, 2, shared)
    supplied = report(
        gravity=Quantity(981 * u.Gal, name="reading") + shared,
        observation_ids=("first", "second"),
        statistical_error=0.5 * u.uGal,
    )
    first, second = tmp_path / "report", tmp_path / "fitted"
    supplied.save(first)
    fitted.save(second)
    with pytest.raises(FileExistsError):
        fitted.save(first)
    with pytest.raises(ValueError, match="revision archive"):
        GABLRevision.load(second)

    visits = Occupations.from_files({"A": first, "B": second})
    restored = visits["A"]
    assert restored.revision is None
    assert restored.start == supplied.start and restored.end == supplied.end
    assert restored.reference == supplied.reference
    assert restored.observation_ids == supplied.observation_ids
    assert restored.statistical_error == supplied.statistical_error
    assert visits.difference("A", "B").uncertainty.missing == ("reading",)
    assert visits.covariance(known_only=True).magnitude[0, 1] == 4
    with pytest.raises(ValueError, match="no fitted"):
        visits.with_revision("A", fitted.revision)

    fitted.revision.save(first, overwrite=True)
    with pytest.raises(ValueError, match="absolute archive"):
        AbsoluteOccupation.load(first)
    fitted.save(first, overwrite=True)
    with pytest.raises(ValueError, match="Reused acquisition"):
        Occupations.from_files({"A": first, "B": second})
    first.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="archive"):
        AbsoluteOccupation.load(first)


def test_failed_collection_leaves_registry_unchanged(tmp_path):
    registry = SourceRegistry()
    first, second = tmp_path / "one", tmp_path / "two"
    state = QuantityState.capture(Quantity(1 * u.uGal, uncertainty=1, name="level"))
    conflict = replace(state, effects=(replace(state.effects[0], name="other"),))
    report(gravity=state.restore()).save(first)
    report(gravity=conflict.restore(), acquisition_id="day2").save(second)

    with pytest.raises(ValueError, match="Conflicting"):
        Occupations.from_files({"A": first, "B": second}, sources=registry)

    AbsoluteOccupation.load(second, sources=registry)
    with pytest.raises(ValueError, match="Conflicting"):
        AbsoluteOccupation.load(first, sources=registry)


def test_revision_must_preserve_observations_and_reporting_conditions():
    shared = Quantity(0 * u.uGal, uncertainty=2)
    visit = small_visit(4, 1, shared)
    visits = Occupations({"A": visit})
    retargeted = visit.revision.transfer(height=1.2 * u.m, reason="Test new target")
    separate = small_visit(4, 1, shared)

    assert separate.acquisition_id == visit.acquisition_id
    with pytest.raises(ValueError, match="revision tree"):
        visits.with_revision("A", separate.revision)
    with pytest.raises(ValueError, match="reporting conditions"):
        visits.with_revision("A", retargeted)
    with pytest.raises(TypeError, match="GABLRevision"):
        visits.with_revision("A", visit)
    with pytest.raises(KeyError):
        visits.with_revision("B", visit.revision)

    a, b = report(), report(acquisition_id="day-2")
    baseline = Occupations({"A": a, "B": b})
    with pytest.raises(ValueError, match="same visit labels"):
        visits.changes_from(baseline)
    for change in (
        dict(acquisition_id="day-3"),
        dict(observation_ids=["new"]),
        dict(instrument="other"),
    ):
        revised = Occupations({"A": a, "B": replace(b, **change)})
        with pytest.raises(ValueError, match="Different acquisition"):
            revised.changes_from(baseline)


def test_changes_cancel_unchanged_sources_before_projecting_pairs():
    # A unit change in B's response is below the spacing at A's response.
    error = Quantity(0 * u.uGal, uncertainty=1)
    a = report(gravity=error * 2**55)
    b = report(gravity=error, acquisition_id="other")
    before = Occupations({"A": a, "B": b})
    after = Occupations({"B": replace(b, gravity=error * 2 + 1 * u.uGal), "A": a})

    change = after.changes_from(before)
    reverse = after.changes_from(before, iter([("B", "A")]))

    assert change.nominal.magnitude.tolist() == [1]
    assert change.uncertainty.std.magnitude.tolist() == [1]
    assert change.covariance(reverse).magnitude.tolist() == [[-1]]


def test_three_saved_visits_in_offline_interpreters(tmp_path):
    shared = Quantity(0 * u.uGal, uncertainty=2, name="reference")
    visits = Occupations(
        {
            label: small_visit(n, day, shared)
            for day, (label, n) in enumerate(zip("ABC", (4, 5, 7), strict=True), 1)
        }
    )
    paths = []
    for name, visit in visits.items():
        paths.append(tmp_path / name)
        visit.save(paths[-1])

    # The rows are B - A, C - A, C - B. Allow binary64 summation error
    # from the two different projection orders in µGal².
    design = np.array([[-1, 1, 0], [-1, 0, 1], [0, -1, 1]])
    expected = design @ visits.covariance().magnitude @ design.T
    client = Path(__file__).with_name("comparison_client.py").resolve()
    for order in (paths, paths[::-1]):
        completed = subprocess.run(
            [sys.executable, client, *order],
            cwd=tmp_path,
            check=True,
            stdout=subprocess.PIPE,
            text=True,
            timeout=90,
        )
        result = json.loads(completed.stdout)

        assert result["order"] == [p.name for p in order]
        np.testing.assert_array_equal(
            result["gravity"], design @ visits.gravity.nominal.magnitude
        )
        np.testing.assert_allclose(result["covariance"], expected, atol=1e-13, rtol=0)
        effects = np.asarray(result["changes"])
        np.testing.assert_array_equal(effects, design[:, 1] * effects[0])
        covariance = np.asarray(result["change_covariance"])
        np.testing.assert_array_equal(
            covariance, np.outer(design[:, 1], design[:, 1]) * covariance[0, 0]
        )
