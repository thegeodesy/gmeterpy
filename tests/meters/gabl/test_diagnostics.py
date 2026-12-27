"""Independent projections of a fitted GABL occupation."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.meters.gabl import GABLDiagnostics, GABLRevision


def test_physical_membership_utc_and_covariance(layered_revision):
    rev = layered_revision
    d = rev.diagnostics()
    assert isinstance(d, GABLDiagnostics)
    assert d.revision_id == rev.record.id and d.reference_height == 1.3 * u.m
    assert len(d.membership) == 60 and len(d.drops.table) == 48
    excluded = d.membership.loc[~d.membership.accepted]
    assert (excluded.weight == 0).all()
    assert d.sessions.table.id.tolist() == ["S0", "S1", "S2", "S3"]
    assert d.series.table.id.tolist()[:3] == [("S0", i) for i in range(3)]
    assert d.bearings.table.id.tolist() == ["n", "s"]
    assert d.series.table.epoch.iloc[0] == pd.Timestamp(
        "2025-01-01T23:50:16.666666667Z"
    )
    assert d.sessions.table.epoch.iloc[1].day == 2

    rows = rev.drop_contributions
    active = rows.loc[rows.accepted]
    raw = rev.estimate().drop_gravity
    for level in (d.series, d.sessions, d.bearings):
        table = level.table
        design = np.array(
            [active.id.isin(ids) * active.weight for ids in table.drop_ids]
        )
        shares = design.sum(axis=1)
        np.testing.assert_allclose(table.weight, shares, rtol=0, atol=2e-16)
        design /= shares[:, None]
        # Binary64 rounding in gravity near 1e9 µGal and unit-scale covariance.
        np.testing.assert_allclose(
            level.gravity.nominal.magnitude, design @ active.g_result, atol=5e-7, rtol=0
        )
        expected = design @ raw.covariance(raw).magnitude @ design.T
        np.testing.assert_allclose(
            level.covariance().magnitude, expected, atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(
            shares @ table.gravity_ugal, rev.gravity.magnitude, atol=5e-7, rtol=0
        )
        assert table.accepted.sum() == 48 and table.recorded.sum() == 60

    table.loc[0, "weight"] = -1
    assert d.bearings.table.weight.min() > 0
    assert d.sessions.gravity.covariance(d.series.gravity).shape == (4, 12)


def test_unresolved_constant_cancels_across_groups(layered_revision, tmp_path):
    rev = layered_revision
    inputs = replace(
        rev.inputs,
        corrections={
            "c_polar": Quantity(0 * u.uGal, name="offset"),
            "c_vac": 0 * u.uGal,
        },
    )
    trial = rev.with_uncertainties(inputs, reason="Unverified offset")
    path = tmp_path / "result"
    trial.save(path)
    d = GABLRevision.load(path).diagnostics()

    with pytest.raises(ValueError, match="offset"):
        d.series.covariance()
    assert d.series.covariance(known_only=True).shape == (12, 12)
    assert (d.series.gravity[0] - d.series.gravity[2]).uncertainty.missing == ()
    assert (d.bearings.gravity[0] - d.sessions.gravity[0]).uncertainty.missing == ()


def test_repeated_epochs_and_inactive_group(fitted_project):
    rev = fitted_project.snapshot()
    original = rev.diagnostics()
    assert original.reference_height is None
    assert original.drops.table.epoch.duplicated().any()

    keys = original.sessions.table.drop_ids.iloc[0]
    trial = rev.revise_screening(reject=keys, reason="Hold out a session")
    reviewed = trial.diagnostics()
    assert reviewed.sessions.table.id.tolist() == ["second"]
    assert len(reviewed.membership) == len(original.membership)
    assert len(original.sessions.table) == 2


def test_diagnostics_reject_divergent_saved_weights(layered_revision):
    contributions = layered_revision.drop_contributions
    contributions.loc[0, "weight"] *= 2
    broken = replace(layered_revision, _contributions=contributions)
    with pytest.raises(ValueError, match="weights"):
        broken.diagnostics()
