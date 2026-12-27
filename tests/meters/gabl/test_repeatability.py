"""Check GABL scatter against pairwise contrasts and direct projections."""

import json
import subprocess
import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.meters.gabl import GABLRevision, series_repeatability


def test_drop_excess_by_direct_pair_contrasts(layered_revision):
    d = layered_revision.diagnostics()
    trial = d.drop_repeatability()
    rows = trial.table
    drops = d.drops.table
    g = d.drops.gravity.nominal.magnitude
    covariance = d.drops.covariance().magnitude
    added = np.zeros(len(g))
    for row in rows.itertuples():
        ix = np.flatnonzero((drops.session == row.id[0]) & (drops.series == row.id[1]))
        pairs = list(combinations(ix, 2))
        measured = np.mean([(g[i] - g[j]) ** 2 / 2 for i, j in pairs])
        predicted = np.mean(
            [
                (covariance[i, i] + covariance[j, j]) / 2 - covariance[i, j]
                for i, j in pairs
            ]
        )
        # Different summation orders for binary64 pair and sample moments.
        assert row.observed_ugal2 == pytest.approx(measured, rel=2e-15)
        assert row.modeled_ugal2 == pytest.approx(predicted, abs=3e-15, rel=0)
        added[ix] = measured - predicted

    assert trial.pooled.dof == 48 - 12
    assert trial.pooled.excess_ugal2 == pytest.approx(
        np.average(rows.excess_ugal2, weights=rows.dof)
    )
    expected = (drops.weight.to_numpy() ** 2) @ added
    assert trial.occupation_variance.m_as(u.uGal**2) == pytest.approx(
        expected, rel=2e-15
    )
    rows.loc[0, "excess_ugal2"] = -999
    assert trial.table.excess_ugal2.min() > 0


def test_existing_noise_exceeds_scatter_and_unresolved_contrasts(layered_revision):
    rev = layered_revision
    ids = tuple(rev.drop_review.id)

    def diagnose(error):
        settings = replace(
            rev.inputs,
            drop_ids=ids,
            corrections={"c_polar": error, "c_vac": 0 * u.uGal},
        )
        return (
            rev.with_uncertainties(settings, reason="Test noise")
            .diagnostics()
            .drop_repeatability()
        )

    offset = Quantity(0 * u.uGal, name="unresolved zero")
    independent = Quantity(np.zeros(len(ids)) * u.uGal, uncertainty=100, name="noise")
    trial = diagnose(offset + independent)
    assert (trial.table.excess_ugal2 < 0).all()
    assert trial.pooled.excess_ugal2 < 0
    assert trial.occupation_variance == 0 * u.uGal**2
    with pytest.raises(ValueError, match="unresolved noise"):
        diagnose(Quantity(np.zeros(len(ids)) * u.uGal, name="unresolved noise"))


def test_singleton_physical_series_cannot_estimate_scatter(layered_revision):
    rev = layered_revision.reprocess(mean_by="azimuth", reason="Pool series")
    keys = rev.diagnostics().series.table.drop_ids.iloc[0]
    partial = rev.revise_screening(reject=keys[1:], reason="Test singleton")
    with pytest.raises(ValueError, match="two accepted drops"):
        partial.diagnostics().drop_repeatability()


def test_correlated_noise_and_small_varying_unknown(layered_revision):
    rev = layered_revision
    ids = tuple(rev.drop_review.id)
    factors = np.arange(len(ids), dtype=float)
    error = Quantity(0 * u.uGal, uncertainty=2) * factors
    settings = replace(
        rev.inputs, drop_ids=ids, corrections={"c_polar": error, "c_vac": 0 * u.uGal}
    )
    d = rev.with_uncertainties(settings, reason="Correlated offset").diagnostics()
    excess = d.drop_repeatability().table
    baseline = rev.diagnostics().drop_repeatability().table

    # Accepted rows of the first series have signed effects 0, 4, 6 µGal.
    difference = excess.modeled_ugal2.iloc[0] - baseline.modeled_ugal2.iloc[0]
    assert difference == pytest.approx(np.var([0, 4, 6], ddof=1), rel=2e-15)

    unknown = Quantity(0 * u.uGal, name="slight change")
    settings = replace(
        settings,
        corrections={
            "c_polar": unknown * (1 + np.finfo(float).eps * factors),
            "c_vac": 0 * u.uGal,
        },
    )
    d = rev.with_uncertainties(settings, reason="Unknown response").diagnostics()
    with pytest.raises(ValueError, match="slight change"):
        d.drop_repeatability()


def test_series_pool_includes_projected_drop_errors(layered_visits):
    result = series_repeatability(layered_visits)
    table = result.table
    assert table.dof.tolist() == [2] * 4

    d = layered_visits["A"].revision.diagnostics()
    means = d.series.gravity.nominal.magnitude
    covariance = d.series.covariance().magnitude + np.diag(
        result.drops["A"].table.mean_ugal2
    )
    for i, row in enumerate(table.itertuples()):
        ix = slice(3 * i, 3 * (i + 1))
        c = covariance[ix, ix]
        # Centered sum of squares divided by two degrees of freedom.
        model = (np.trace(c) - c.sum() / 3) / 2
        assert row.modeled_ugal2 == pytest.approx(model, rel=1e-14)
        assert row.observed_ugal2 == pytest.approx(np.var(means[ix], ddof=1), rel=1e-14)
        assert row.omit_ugal2 == pytest.approx(table.drop(i).excess_ugal2.mean())
    assert result.excess.magnitude == pytest.approx(table.excess_ugal2.mean())
    assert result.variance.units == u.uGal**2

    # Every unordered pair enters exactly once and stays within its session.
    lags = result.lags([0, 10] * u.min)
    assert lags.pairs.item() == 12
    assert lags.excess_ugal2.item() == pytest.approx(result.excess.magnitude, rel=1e-13)


def test_lag_bins_respect_actual_exclusions_and_group_boundaries(layered_visits):
    result = series_repeatability(layered_visits)
    noise = result.drops["A"]
    lags = noise.lags([0, 10, 20, 60, 10000] * u.s)
    # The second drop of every series was excluded. Consecutive gaps
    # of ten seconds remain only after the twenty-second gap.
    assert lags.pairs.tolist() == [0, 24, 52, 0]
    assert lags.mean_lag_s.iloc[1] == 10
    assert lags.correlation.isna().tolist() == [True, False, False, True]
    assert (lags.correlation.dropna().abs() <= 1).all()
    assert noise.lags([0, 1] * u.min).pairs.item() == 76

    for bad in (
        [1, 0] * u.min,
        [0, np.inf] * u.s,
        [0] * u.s,
        [-1, 0] * u.s,
        [1, 2] * u.m,
    ):
        with pytest.raises(ValueError):
            noise.lags(bad)
    with pytest.raises(TypeError):
        result.lags([0, 10])
    with pytest.raises(ValueError, match="Masked"):
        noise.lags(u.Quantity(np.ma.array([0, 10, 20], mask=[False, True, False]), u.s))


def test_pooled_negative_estimate_and_no_series_replication(layered_visits):
    visits = layered_visits
    rev = visits["A"].revision
    settings = replace(
        rev.inputs,
        drop_ids=tuple(rev.drop_review.id),
        corrections={
            "c_polar": Quantity(np.zeros(60) * u.uGal, uncertainty=200),
            "c_vac": 0 * u.uGal,
        },
    )
    updated = rev.with_uncertainties(settings, reason="Large recorded uncertainty")
    study = series_repeatability(visits.with_revision("A", updated))
    assert study.excess.magnitude < 0 and study.variance.magnitude == 0

    remove = tuple(key for key in rev.estimate().drop_ids if key[1] > 0)
    trial = rev.revise_screening(reject=remove, reason="Single series per session")
    with pytest.raises(ValueError, match="at least two"):
        series_repeatability(visits.with_revision("A", trial))


def test_fixed_scenarios_keep_nominal_results_and_share_drops(layered_visits, tmp_path):
    rev = layered_visits["A"].revision
    study = series_repeatability(layered_visits)
    assert study.variance.magnitude > 0
    drops = rev.with_repeatability(study.drops["A"], reason="Drop noise")
    both = rev.with_repeatability(study, reason="Additional series offsets")
    drops.save(tmp_path / "first")
    both.save(tmp_path / "second")

    full = GABLRevision.load(tmp_path / "second")
    first = GABLRevision.load(tmp_path / "first")
    assert full.inputs.repeatability == both.inputs.repeatability
    assert full.record.operation == "repeatability" and full.parent.record == rev.record
    assert full.gravity == rev.gravity and full.drop_contributions.equals(
        rev.drop_contributions
    )
    assert full.estimate().statistical_error == rev.estimate().statistical_error
    assert full.replay().matches and first.replay().matches

    # The difference between scenarios has only the per-series offsets.
    increment = full.estimate().drop_gravity - first.estimate().drop_gravity
    ids = first.estimate().drop_ids
    block = np.array([[a[:2] == b[:2] for b in ids] for a in ids])
    np.testing.assert_allclose(
        increment.covariance(increment).magnitude,
        block * study.variance.magnitude,
        rtol=2e-15,
        atol=0,
    )
    weights = study.drops["A"].table.weight.to_numpy()
    delta = full.estimate().gravity - first.estimate().gravity
    assert delta.nominal.magnitude == 0
    assert delta.uncertainty.std.magnitude**2 == pytest.approx(
        study.variance.magnitude * (weights @ weights), rel=2e-15
    )
    extra = first.estimate().gravity - rev.estimate().gravity
    assert extra.uncertainty.std.magnitude**2 == pytest.approx(
        study.drops["A"].occupation_variance.magnitude, rel=2e-15
    )


def test_screening_keeps_sources_and_reestimation_is_explicit(layered_visits):
    rev = layered_visits["A"].revision
    study = series_repeatability(layered_visits)
    full = rev.with_repeatability(study, reason="Fixed scales")
    key = rev.estimate().drop_ids[0]
    trial = full.revise_screening(reject=key, reason="Review")
    back = trial.revise_screening(reinstate=key, reason="End test")

    assert trial.inputs.repeatability == full.inputs.repeatability
    assert (
        back.estimate().gravity - full.estimate().gravity
    ).uncertainty.std.magnitude == 0
    assert (
        trial.estimate().gravity - full.estimate().gravity
    ).uncertainty.std.magnitude > 0
    with pytest.raises(ValueError, match="already assigned"):
        full.with_repeatability(study, reason="Duplicate")
    with pytest.raises(ValueError, match="already assigned"):
        full.diagnostics().drop_repeatability()
    edited = rev.revise_screening(reject=key, reason="New selection")
    with pytest.raises(ValueError, match="different revision"):
        edited.with_repeatability(study, reason="Stale")

    fresh = edited.diagnostics().drop_repeatability()
    reassessed = edited.with_repeatability(
        fresh, reason="Estimate on revised selection"
    )
    assert reassessed.inputs.repeatability.revision_ids == (edited.record.id,)
    with pytest.raises(ValueError, match="nonnegative"):
        replace(full.inputs.repeatability, series_variance=-1)


def test_fully_excluded_series_has_no_inferred_variance(layered_revision):
    rev = layered_revision
    keys = rev.diagnostics().series.table.drop_ids.iloc[0]
    partial = rev.revise_screening(reject=keys, reason="Exclude a series")
    trial = partial.with_repeatability(
        partial.diagnostics().drop_repeatability(), reason="Selected series"
    )
    with pytest.raises(ValueError, match="reinstated series"):
        trial.revise_screening(reinstate=keys, reason="Reinstate")
    assert trial.parent is partial


def test_assignment_provenance_and_explicit_removal(layered_revision):
    rev = layered_revision
    trial = rev.with_repeatability(
        rev.diagnostics().drop_repeatability(), reason="Trial"
    )
    with pytest.raises(ValueError, match="with_repeatability"):
        rev.with_uncertainties(trial.inputs, reason="Bypass")
    with pytest.raises(ValueError, match="with_repeatability"):
        rev.project.snapshot(trial.inputs)

    model = trial.inputs.repeatability
    pairs = [list(entry) for entry in model.drop_variances]
    normalized = replace(model, drop_variances=pairs)
    pairs[0][1] = -1
    assert normalized == model
    removed = trial.with_uncertainties(rev.inputs, reason="Remove extra noise")
    assert removed.inputs.repeatability is None
    assert (
        removed.estimate().gravity - rev.estimate().gravity
    ).uncertainty.std.magnitude == 0


def test_consistency_of_archived_scenarios_offline(repeated_campaign, tmp_path):
    visits = repeated_campaign
    study = series_repeatability(visits)
    paths = []
    saved = visits
    for label, visit in visits.items():
        trial = visit.revision.with_repeatability(study, reason="Empirical trial")
        saved = saved.with_revision(label, trial)
        path = tmp_path / label
        saved[label].save(path)
        paths.append(path)

    # Direct covariance increments from independent drop and series errors.
    noise = np.array(
        [result.occupation_variance.magnitude for result in study.drops.values()]
    )
    common = np.array(
        [
            study.variance.magnitude * (result.table.weight**2).sum()
            for result in study.drops.values()
        ]
    )
    expected = []
    values = visits.gravity.nominal.magnitude
    centered = values - values[0]
    for component in (np.zeros(3), noise, noise + common):
        c = visits.covariance().magnitude + np.diag(component)
        root = np.linalg.cholesky(c)
        design = np.linalg.solve(root, np.ones((3, 1)))
        rhs = np.linalg.solve(root, centered)
        expected.append(np.linalg.lstsq(design, rhs, rcond=None)[1].item())

    client = Path(__file__).with_name("consistency_client.py").resolve()
    results = []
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
        # Full observations include a large shared zero. Contrast whitening
        # removes it before solving and is better conditioned than full QR.
        np.testing.assert_allclose(result[:3], expected, rtol=1e-9, atol=1e-12)
        results.append(result)
    np.testing.assert_allclose(results[0], results[1], rtol=1e-13, atol=1e-13)
