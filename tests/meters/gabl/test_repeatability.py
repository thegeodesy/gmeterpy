"""Check GABL scatter against pairwise contrasts and direct projections."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from astropy import units as u
from astropy.utils.masked import Masked

from gmeterpy import Quantity
from gmeterpy.meters.gabl import series_repeatability


def test_drop_excess_by_direct_pair_contrasts(layered_revision):
    d = layered_revision.diagnostics()
    trial = d.drop_repeatability()
    rows = trial.table
    drops = d.drops.table
    g = d.drops.gravity.nominal.value
    covariance = d.drops.covariance().value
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
    assert trial.occupation_variance.to_value(u.uGal**2) == pytest.approx(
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
    means = d.series.gravity.nominal.value
    covariance = d.series.covariance().value + np.diag(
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
    assert result.excess.value == pytest.approx(table.excess_ugal2.mean())
    assert result.variance.unit == u.uGal**2

    # Every unordered pair enters exactly once and stays within its session.
    lags = result.lags([0, 10] * u.min)
    assert lags.pairs.item() == 12
    assert lags.excess_ugal2.item() == pytest.approx(result.excess.value, rel=1e-13)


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
        noise.lags(Masked([0, 10, 20] * u.s, mask=[False, True, False]))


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
    assert study.excess.value < 0 and study.variance.value == 0

    remove = tuple(key for key in rev.estimate().drop_ids if key[1] > 0)
    trial = rev.revise_screening(reject=remove, reason="Single series per session")
    with pytest.raises(ValueError, match="at least two"):
        series_repeatability(visits.with_revision("A", trial))
