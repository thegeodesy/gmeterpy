"""Absolute observations from transferred fits and independent reports."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from astropy import units as u

from gmeterpy import Quantity
from gmeterpy.analysis import AbsoluteOccupation
from gmeterpy.meters.gabl import GABLRevision, UncertaintyInputs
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
