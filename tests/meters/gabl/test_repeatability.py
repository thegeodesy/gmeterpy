"""Check GABL scatter against pairwise contrasts and direct projections."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from astropy import units as u

from gmeterpy import Quantity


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
