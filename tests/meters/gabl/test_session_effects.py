"""Bearing contrasts and a direct full-intercept GLS control."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.meters.gabl import GABLRevision


def test_session_rate_matches_full_design(layered_revision, tmp_path):
    path = tmp_path / "sessions"
    layered_revision.save(path)
    d = GABLRevision.load(path).diagnostics()
    result = d.session_effects()
    assert result.trend_status == "estimated"
    assert result.dof == 1 and result.slope.nominal.units == u.uGal / u.h
    assert result.table.kind.tolist() == ["repeat", "repeat", "opposite"]
    assert result.table.start.tolist() == ["S0", "S1", "s"]
    assert result.table.end.tolist() == ["S2", "S3", "n"]
    assert not result.table.disjoint.any()

    # Independently fit one intercept per bearing and a common slope.
    rows = d.sessions.table
    hours = (rows.epoch - rows.epoch.min()) / pd.Timedelta(hours=1)
    design = np.column_stack([rows.bearing == "n", rows.bearing == "s", hours])
    y = rows.gravity_ugal.to_numpy() - rows.gravity_ugal.iloc[0]
    root = np.linalg.cholesky(d.sessions.covariance().magnitude)
    x = np.linalg.solve(root, design)
    rhs = np.linalg.solve(root, y)
    beta, residuals, rank, _ = np.linalg.lstsq(x, rhs, rcond=None)
    assert rank == 3
    # The full design retains a large common zero that cancels in
    # the contrast fit. Allow for conditioning of the whitening solve.
    assert result.slope.nominal.magnitude == pytest.approx(
        beta[-1], rel=1e-10, abs=1e-10
    )
    assert result.chi_square == pytest.approx(residuals.item(), rel=1e-9, abs=1e-10)
    expected = np.linalg.solve(x.T @ x, [0, 0, 1])[-1]
    assert result.slope.uncertainty.std.magnitude**2 == pytest.approx(
        expected, rel=1e-10
    )
    raw = d.bearings.gravity[0] - d.bearings.gravity[1]
    assert raw.nominal == result.differences[2].nominal
    adjusted = raw - result.slope * (result.table.elapsed_h.iloc[2] * u.h)
    assert (adjusted - result.adjusted[2]).uncertainty.std.magnitude == 0
    assert (
        result.offsets.nominal.magnitude.tolist()
        == result.sessions.offset_ugal.tolist()
    )
    table = result.table
    table.loc[0, "delta_ugal"] = 0
    assert result.table.delta_ugal.iloc[0] != 0


def test_nonoverlap_and_no_repeats(layered_revision):
    rev = layered_revision
    remove = tuple(key for key in rev.estimate().drop_ids if key[0] in {"S2", "S3"})
    early = rev.revise_screening(reject=remove, reason="Earlier pair")
    result = early.diagnostics().session_effects()

    assert result.trend_status == "no repeated bearing"
    assert result.slope is None and result.adjusted is None and result.dof is None
    assert result.table.disjoint.item() and result.table.elapsed_h.item() < 0
    assert result.table.adjusted_ugal.isna().all()

    one = early.revise_screening(
        reject=early.diagnostics().sessions.table.drop_ids.iloc[1], reason="One bearing"
    )
    single = one.diagnostics().session_effects()
    assert single.table.empty and single.differences is None
    assert single.offsets.nominal.magnitude.item() == 0


def test_unavailable_rate_does_not_invent_information(layered_revision, fitted_project):
    with pytest.raises(ValueError, match="common reporting height"):
        fitted_project.snapshot().diagnostics().session_effects()

    d = layered_revision.diagnostics()
    rows = d.sessions.table
    rows["epoch"] = rows.epoch.iloc[0]
    fixed = replace(d, sessions=replace(d.sessions, _rows=rows))
    assert fixed.session_effects().trend_status == "no time separation"

    gravity = d.sessions.gravity.nominal
    for values, status in (
        (Quantity(gravity, name="unverified"), "unresolved contrast uncertainty"),
        (Quantity.exact(gravity), "singular contrast covariance"),
    ):
        trial = replace(d, sessions=replace(d.sessions, gravity=values))
        result = trial.session_effects()
        assert result.trend_status == status and result.slope is None
        assert len(result.table) == 3


def test_trend_with_different_precision_by_bearing(layered_revision):
    d = layered_revision.diagnostics()
    values = Quantity([0, 0, 2, 12] * u.uGal, uncertainty=[1e-6, 1e3, 1e-6, 1e3])
    effects = replace(d, sessions=replace(d.sessions, gravity=values)).session_effects()
    assert effects.trend_status == "estimated"
    # The second pair has 10^-18 times the weight of the first.
    expected = 2 / effects.table.elapsed_h.iloc[0]
    assert effects.slope.nominal.magnitude == pytest.approx(expected, rel=1e-14)
