"""Absolute observations from transferred fits and independent reports."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from astropy import units as u

from gmeterpy import Quantity
from gmeterpy.analysis import AbsoluteOccupation, Occupations
from gmeterpy.meters.freefall import FreeFallDrop
from gmeterpy.meters.gabl import GABLProject, GABLRevision, UncertaintyInputs
from gmeterpy.models import VerticalGravityProfile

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
    assert value.statistical_error.to_value(u.uGal) == pytest.approx(2, abs=1e-15)
    assert value.gravity.uncertainty.missing == ("reported gravity",)
    assert value.revision is None and value.observation_ids == ()

    shared = Quantity(981000 * u.mGal, uncertainty=0.002)
    a = report(gravity=shared, statistical_error=3 * u.uGal)
    b = report(gravity=shared, start=a.end, acquisition_id="day-2")
    assert a.gravity.uncertainty.std.value == pytest.approx(2)
    assert a.gravity.covariance(b.gravity).to_value(u.uGal**2) == pytest.approx(4)
    assert (a.gravity - b.gravity).uncertainty.std.value == 0


def test_tide_system_checks_provider_metadata(fitted_project):
    profile = VerticalGravityProfile(
        [0, -300], station="A", height_datum="mark", height_range=(0.0, 1.5)
    )
    tide = np.zeros(len(fitted_project.data)) * u.uGal
    tide.info.meta = {"tide_system": "zero-tide"}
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
    assert (observation.gravity - result.gravity).uncertainty.std.value == 0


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
    np.testing.assert_array_equal(visits.gravity.nominal.value, [12, 10])
    np.testing.assert_array_equal(
        visits.gravity.covariance(visits.gravity).value, [[5, 4], [4, 5]]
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
        barometer=0 * u.cds.mmHg,
        baro_factor=0 * u.uGal / u.cds.mmHg,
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
    assert visits.differences().covariance().value.item() > 0
    assert visits.source_table("a", "b").set_index("source").loc["reference", "cancels"]

    for other in (
        small_visit(7, 2, shared, variable=True),
        small_visit(7, 2, Quantity(0 * u.uGal, name="reference")),
    ):
        delta = Occupations({"a": a, "b": other}).difference("a", "b")
        assert "reference" in delta.uncertainty.missing
