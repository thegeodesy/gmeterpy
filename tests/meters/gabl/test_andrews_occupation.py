"""Check robust occupation means, sampling errors and source responses."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.meters.gabl import AndrewsOccupation, GABLProject, UncertaintyInputs
from gmeterpy.models import VerticalGravityProfile


def _rows():
    # Repeat north at twice the scatter. Opposite signs within each pair
    # must cancel independently of the number of sessions and their errors.
    offsets = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    levels = [110, 120, 90, 75, 125]
    samples = [
        level + scale * offsets
        for level, scale in zip(levels, [1, 2, 3, 4, 5], strict=True)
    ]
    return pd.DataFrame(
        dict(
            seance=np.repeat(np.arange(5), 7),
            azimuth=np.repeat(list("nnswe"), 7),
            nn=np.tile(np.arange(7), 5),
            series=1,
            accepted=True,
            g=np.concatenate(samples),
        ),
        index=pd.date_range("2025-01-01", periods=7, freq="1s").repeat(5),
    )


def test_balanced_weights_and_precision():
    project = GABLProject(data=_rows())
    result = project.andrews_occupation()
    assert isinstance(result, AndrewsOccupation)
    coefficients = np.array([0.2, 0.05, 0.25, 0.25, 0.25])
    np.testing.assert_allclose(
        result.summary.occupation_weight, coefficients, atol=1e-14, rtol=0
    )
    assert result.azimuths.loc["n", "g_result"] == pytest.approx(112)
    assert result.directions.loc["ns", "g_result"] == pytest.approx(101)
    assert result.directions.loc["we", "g_result"] == pytest.approx(100)
    assert result.gravity.nominal.m_as(u.uGal) == pytest.approx(100.5)
    # Independent H1 sampling errors scale with the offsets.
    error = result.summary.stderr.iloc[0] * np.linalg.norm(
        coefficients * np.arange(1, 6)
    )
    assert result.statistical_error.m_as(u.uGal) == pytest.approx(error, rel=1e-13)
    assert result.drops.occupation_weight @ result.drops.g_result == pytest.approx(
        100.5
    )
    assert result.uncertainty_budget.missing
    assert np.isnan(result.final.known_std.item())
    with pytest.raises(ValueError, match="fitted"):
        project.andrews_occupation(UncertaintyInputs())


def test_unpaired_azimuth():
    with pytest.raises(ValueError, match="opposing"):
        GABLProject(data=_rows().iloc[:-7]).andrews_occupation()


def test_derivative_includes_scale_and_can_be_negative():
    rows = _rows()
    rows.loc[rows.seance == 0, "g"] = [-5, -2, -1, 0, 1, 3, 8]
    fit = GABLProject(data=rows).andrews_occupation()
    weights = fit.summary.occupation_weight.to_numpy()
    assert min(fit.drops.sensitivity) < 0

    direction = np.random.default_rng(721).normal(size=len(rows))

    def displaced(delta):
        shifted = rows.assign(g=rows.g + delta * direction)
        return weights @ GABLProject(data=shifted).andrews_sessions().summary.g_result

    # Fixed session coefficients. The symmetric step balances truncation
    # against the 1e-12 scale-relative iteration tolerance.
    step = 1e-4
    difference = (displaced(step) - displaced(-step)) / (2 * step)
    assert fit.drops.sensitivity @ direction == pytest.approx(
        difference, abs=2e-6, rel=0
    )
    assert fit.drops.sensitivity.sum() == pytest.approx(1, abs=1e-13)


@pytest.fixture
def paired(fitted_project):
    fitted_project.data.loc[fitted_project.data.seance == "second", "azimuth"] = "s"
    return fitted_project.reprocess()


EXACT = UncertaintyInputs(
    laser_scale=1,
    clock_scale=1,
    barometer=0 * u.mmHg,
    baro_factor=0 * u.uGal / u.mmHg,
    corrections=dict(c_vac=0 * u.uGal, c_polar=0 * u.uGal),
)


def test_physical_budget_preserves_shared_sources(paired):
    before = paired.data.copy()
    initial = paired.andrews_occupation()
    assert "barometer" in initial.uncertainty_budget.missing
    with pytest.raises(ValueError, match="Missing standard"):
        _ = initial.uncertainty_budget.std

    baseline = paired.andrews_occupation(EXACT)
    variance = baseline.uncertainty_budget.std.m_as(u.uGal) ** 2
    shared = Quantity(0 * u.uGal, uncertainty=2.0, name="common")
    for sign in (-1, 1):
        settings = replace(EXACT, corrections=dict(c_polar=shared, c_vac=shared * sign))
        result = paired.andrews_occupation(settings)
        # Shared offsets reinforce or cancel even across different sessions.
        extra = (2 * (1 + sign)) ** 2
        assert result.uncertainty_budget.std.m_as(u.uGal) ** 2 == pytest.approx(
            variance + extra, abs=1e-12, rel=0
        )
        groups = result.session_gravity
        assert groups.covariance(groups).m_as(u.uGal**2)[0, 1] == pytest.approx(
            extra, abs=1e-12
        )
        assert result.statistical_error == baseline.statistical_error
    pd.testing.assert_frame_equal(before, paired.data)


def test_transfer_before_fit(paired):
    profile = VerticalGravityProfile(
        [0, -300], station="A", height_datum="mark", height_range=(0, 1.4)
    )
    high = paired.transfer(height=1.3 * u.m, profile=profile, height_datum="mark")
    low = paired.transfer(height=1.2 * u.m, profile=profile, height_datum="mark")
    inputs = replace(
        EXACT,
        profile_errors=Quantity([0] * u.uGal, uncertainty=2.0, name="profile"),
        setup_errors=0 * u.m,
    )
    upper = high.andrews_occupation(inputs)
    lower = low.andrews_occupation(inputs)
    assert upper.final.reference_height_m.item() == 1.3
    shift = upper.gravity - lower.gravity
    # The profile intercept and trajectory sources cancel in this contrast.
    assert shift.nominal.m_as(u.uGal) == pytest.approx(-30, abs=3e-7, rel=0)
    assert shift.uncertainty.std.m_as(u.uGal) == pytest.approx(0.2, abs=1e-8, rel=0)


def test_conflicting_height_datums(paired):
    paired.data["height_datum"] = ["mark"] * 12 + ["floor"] * 12
    paired.reprocess()
    with pytest.raises(ValueError, match="Conflicting GABL height datums"):
        paired.andrews_occupation()


def test_even_sample_with_large_common_offset():
    rows = _rows().iloc[[0, 1, 2, 3, 14, 15, 16, 17]].copy()
    rows["g"] = np.tile(1e308 + np.arange(4) * 1e305, 2)
    fit = GABLProject(data=rows).andrews_occupation()
    assert np.isfinite(fit.drops.sensitivity).all()
    assert fit.drops.sensitivity.sum() == pytest.approx(1, rel=1e-14)


def test_tie_across_median_boundary_has_no_unique_sensitivity():
    rows = _rows()
    rows.loc[rows.seance == 0, "g"] = [-2, -1, -1, 0, 1, 1, 3]
    with pytest.raises(ValueError, match="median residual"):
        GABLProject(data=rows).andrews_occupation()


def test_independent_drop_errors_follow_identity_and_signed_response(paired):
    baseline = paired.andrews_occupation(EXACT)
    ids = tuple(paired.drop_results.id)
    sigma = np.linspace(0.1, 2.0, len(ids))
    errors = Quantity(np.zeros(len(ids)) * u.uGal, uncertainty=sigma, name="per drop")
    inputs = replace(
        EXACT,
        drop_ids=ids[::-1],
        corrections={"c_polar": errors[::-1], "c_vac": 0 * u.uGal},
    )
    fit = paired.andrews_occupation(inputs)
    expected = np.linalg.norm(sigma * baseline.drops.sensitivity)
    # Differencing preserves and cancels common trajectory sources.
    contrast = fit.gravity - baseline.gravity
    assert contrast.uncertainty.std.m_as(u.uGal) == pytest.approx(expected, rel=1e-12)
    assert fit.drops.sensitivity.iloc[0] == 0  # prior exclusion
    assert (fit.drops.sensitivity[fit.drops.weight == 0] == 0).all()
