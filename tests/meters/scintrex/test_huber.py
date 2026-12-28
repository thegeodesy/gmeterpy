"""Independent controls for Huber adjustment of relative gravity surveys."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from thegeodesy import analysis, u
from thegeodesy.metrology import Quantity

from gmeterpy.analysis import (
    Huber,
    RelativeGravityModel,
    RelativeTieBlock,
    fit_calibrated_traverse,
    fit_relative_loop,
    fit_vertical_survey,
    network_reliability,
)
from gmeterpy.io import network_record

# Allow for conversion of 102 mGal to µGal, centring and weight convergence
# at 1e-10 relative tolerance in these small, well-conditioned controls.
ATOL = 2e-9


def test_drift_and_reinstatement(traverse):
    obs = traverse("ABABABABA", noise=[0] * 4 + [5] + [0] * 4, errors=1 * u.uGal)
    spike = obs.ids[4]
    trial = obs.reject(spike, reason="Investigate disturbance")
    restored = trial.accept(spike, reason="Keep with Huber loss")

    omitted = fit_relative_loop(trial, drift="linear", huber=Huber(cutoff=1))
    ordinary = fit_relative_loop(restored, drift="linear")
    fit = fit_relative_loop(restored, drift="linear", huber=Huber(cutoff=1))

    # Symmetry fixes the slope. Four good A readings balance one clipped
    # score, so A moves by 1/4 µGal and the error in the tie is negative.
    assert_allclose(omitted.ties().table.delta_ugal, 17, atol=ATOL, rtol=0)
    assert_allclose(ordinary.ties().table.delta_ugal, 16, atol=ATOL, rtol=0)
    assert_allclose(fit.ties().table.delta_ugal, 16.75, atol=ATOL, rtol=0)
    assert_allclose(fit.drift_rate.nominal.m_as(u.uGal / u.h), 2, atol=ATOL, rtol=0)
    assert fit.table.id.tolist() == list(obs.ids)
    assert fit.chi_square is None and ordinary.huber is None
    assert (fit.rank, fit.dof) == (3, 6)
    assert_allclose(fit.table.weight, 1, atol=ATOL, rtol=0)
    row = fit.table.iloc[4]
    assert_allclose(
        [row.huber_radius, row.huber_weight], [4.75, 1 / 4.75], rtol=0, atol=ATOL
    )

    # Differentiating a saturated score gives zero despite positive weight.
    # Centred times on the remaining readings have sum of squares 60 h².
    assert_allclose(row.leverage, 0, atol=1e-13)
    assert_allclose(fit.covariance()[-1, -1], 1 / 60, atol=1e-13, rtol=0)
    assert_allclose(fit.ties().covariance().magnitude, [[0.5]], atol=1e-13, rtol=0)
    assert_allclose(fit.closures().table.return_ugal.max(), 5, rtol=0, atol=ATOL)


def test_scale_effect_in_estimation_and_propagation(prepared):
    scale = Quantity(1.0, uncertainty=0.1, name="scale")
    item = prepared("AAAAABBBB", [0] * 4 + [5] + [10] * 4, scale=scale, offset=-2)
    model = RelativeGravityModel(reference="A", drift="none", weighting="covariance")
    design = model.bind([item], epoch="day")
    (source,) = scale.responses

    loop = fit_calibrated_traverse(item, drift="none", huber=Huber(cutoff=1))
    with pytest.raises(ValueError, match="Cross-group"):
        design.adjust(huber=Huber(cutoff=1))
    fit = design.adjust(huber=Huber(cutoff=1, shared=(source,)))

    # The signed scale responses are 0 at clean A, 0.5 at the disturbance
    # and 1 at B. Only the clipped score contributes to the fitted scale
    # offset z = 0.5. Reading weights alone omit that offset in the fit.
    assert_allclose(loop.ties().table.delta_ugal, 9.75, atol=ATOL, rtol=0)
    assert_allclose(fit.huber.source_offsets, [0.5], atol=ATOL, rtol=0)
    assert_allclose(fit.ties().table.delta_ugal, 9.25, atol=ATOL, rtol=0)
    assert_allclose(fit.table.residual_ugal.iloc[4], 4.75, atol=ATOL, rtol=0)
    assert_allclose(fit.table.huber_radius.iloc[4], 4.5, atol=ATOL, rtol=0)
    assert fit.chi_square is None

    # Four good readings at each point give 1/4 + 1/4 µGal². Both paths
    # also propagate the same 1 µGal scale effect through the local gain.
    for tie in (fit.ties(), loop.ties()):
        assert_allclose(tie.covariance().magnitude, [[1.5]], atol=ATOL, rtol=0)
        assert_allclose(
            tie.gravity.responses[source].toarray(), [[1]], atol=ATOL, rtol=0
        )
    block = RelativeTieBlock.from_loop(loop.ties(), name="loop", epoch="day")
    assert "Huber" in block.reference

    with pytest.raises(ValueError, match="fixed linear"):
        network_reliability(fit, ("A", "B"))
    with pytest.raises(ValueError, match="fixed linear"):
        network_record(
            fit, {}, {}, epoch=None, correction_basis="static", reference="log"
        )


def test_setups_are_local_to_each_traverse(prepared):
    west = prepared("AABBAA", [0, 0, 10, 10, 0, 0])
    east = prepared(
        "AABBAAA", [5, 5, 10, 10, 0, 0, 42], loop="east", start=8, reject=[6]
    )
    model = RelativeGravityModel(reference="A", drift="none")
    fit = model.adjust(
        [west, east], epoch="day", huber=Huber(groups="setup", cutoff=np.sqrt(2))
    )

    # Three clean A setups each balance one third of a clipped pair.
    assert_allclose(
        fit.parameter("gravity", "B").nominal.magnitude, 10 - 1 / 3, atol=ATOL, rtol=0
    )
    audit = fit.diagnostics().readings
    assert audit.huber_group.nunique() == 6
    assert audit.huber_weight.isna().sum() == 1
    small = audit.query("huber_weight < 1")
    assert_allclose(small.huber_weight, [3 / 14] * 2, atol=ATOL, rtol=0)
    assert small.id.tolist() == list(east.traverse.readings.ids[:2])


def test_correlated_vertical_runs():
    runs = ["a", "b", "c", "d"]
    ties = pd.DataFrame(
        dict(
            runn=np.repeat(runs, 2),
            level_1=[0, 500] * 4,
            level_2=[500, 1000] * 4,
            delta_g=[-150.0] * 6 + [-147.0] * 2,
        )
    )
    keys = pd.MultiIndex.from_product([runs, [0, 500, 1000]])
    levels = pd.DataFrame(np.eye(12), index=keys, columns=keys)
    options = dict(station="A", height_datum="mark", degree=1)
    with pytest.raises(ValueError, match="supplied covariance"):
        fit_vertical_survey(ties, **options, huber=Huber())
    with pytest.raises(ValueError, match="Cross-group"):
        fit_vertical_survey(ties, **options, level_covariance=levels, huber=Huber())

    fit = fit_vertical_survey(
        ties,
        **options,
        level_covariance=levels,
        huber=Huber(groups="run", cutoff=np.sqrt(2)),
    )

    # Each pair of half-metre ties has covariance [[2,-1],[-1,2]].
    # A common residual r gives radius sqrt(2)*abs(r), so the run with
    # the disturbance moves each fitted half-metre change by 1/3 µGal.
    change = fit.difference(0 * u.m, 1 * u.m)
    assert_allclose(change.nominal.magnitude, -300 + 2 / 3, rtol=0, atol=ATOL)
    assert_allclose(change.uncertainty.std.magnitude**2, 2 / 3, rtol=0, atol=ATOL)
    assert_allclose(fit.table.huber_weight, [1] * 6 + [3 / 8] * 2, rtol=0, atol=ATOL)
    assert fit.dof == 7 and fit.level_std is None
    assert "huber_weight" not in ties

    # Reorder rows and resolve per-group cutoffs from retained tie IDs.
    groups = ties.runn.to_dict()
    by_id = Huber(groups=groups, cutoff=dict(a=2, b=3, c=4, d=np.sqrt(2)))
    other = fit_vertical_survey(
        ties.iloc[::-1], **options, level_covariance=levels, huber=by_id
    )
    assert other.huber.groups == tuple(reversed(runs))
    assert_allclose(other.table.huber_cutoff, np.repeat([np.sqrt(2), 4, 3, 2], 2))
    assert_allclose(
        other.amplitudes.nominal.magnitude, change.nominal.magnitude, rtol=0, atol=ATOL
    )


def test_require_declared_scales_and_groups(prepared):
    item = prepared("AABBAA", [0, 0, 10, 10, 0, 10])
    rows = item.traverse.readings
    with pytest.raises(ValueError, match="uncertainty weighting"):
        fit_relative_loop(rows, drift="none", weighting="equal", huber=Huber())
    for mode in ("equal", "setup"):
        model = RelativeGravityModel(reference="A", drift="none", weighting=mode)
        with pytest.raises(ValueError, match="reading or covariance"):
            model.adjust([item], epoch="day", huber=Huber())
    reml = RelativeGravityModel(
        reference="A", drift="none", weighting="reml", reml_terms=("reading",)
    )
    with pytest.raises(ValueError, match="reading or covariance"):
        reml.adjust([item], epoch="day", huber=Huber())
    with pytest.raises(ValueError, match="multi-row"):
        fit_relative_loop(rows, drift="none", huber=Huber(groups="setup"))
    with pytest.raises(ValueError, match="retained observation"):
        fit_relative_loop(rows, drift="none", huber=Huber(groups={"other": "group"}))
    with pytest.raises(ValueError, match="cutoff for each"):
        fit_relative_loop(rows, drift="none", huber=Huber(cutoff={0: 1}))
    with pytest.raises(analysis.ConvergenceError):
        fit_relative_loop(rows, drift="none", huber=Huber(max_iterations=1))


def test_shared_source_requires_identity(prepared):
    scale = Quantity(1.0, uncertainty=0.01, name="scale")
    item = prepared("ABA", [1, 11, 2], scale=scale)
    (source,) = scale.responses
    (other,) = Quantity(1.0, uncertainty=0.01, name="scale").responses
    model = RelativeGravityModel(reference="A", drift="none", weighting="covariance")

    with pytest.raises(ValueError, match="Unknown shared"):
        model.adjust([item], epoch="day", huber=Huber(shared=(other,)))
    with pytest.raises(ValueError, match="network covariance"):
        fit_calibrated_traverse(item, drift="none", huber=Huber(shared=(source,)))
    with pytest.raises(ValueError, match="distinct known"):
        Huber(shared=(source, source))


def test_no_propagation_at_cutoff():
    # Unit residuals for a one-metre interval and unit uncertainty put
    # both scores exactly at their non-differentiable threshold.
    ties = pd.DataFrame(dict(runn=[1, 2], level_1=0, level_2=1000, delta_g=[-1, 1]))

    with pytest.raises(ValueError, match="cutoff"):
        fit_vertical_survey(
            ties,
            station="A",
            height_datum="mark",
            degree=1,
            tie_covariance=pd.DataFrame(np.eye(2)),
            huber=Huber(cutoff=1),
        )
