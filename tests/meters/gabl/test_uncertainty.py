"""Conditional GABL budgets with controlled calibration and fit errors."""

from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from astropy import units as u

from gmeterpy import Quantity
from gmeterpy.meters.freefall import FreeFallDrop, finite_speed_of_light_correction
from gmeterpy.meters.gabl import GABLProject, UncertaintyInputs
from gmeterpy.models import VerticalGravityProfile

PRESSURE = u.cds.mmHg
FACTOR = u.uGal / PRESSURE
FIT_ONLY = UncertaintyInputs(
    laser_scale=1,
    clock_scale=1,
    barometer=0 * PRESSURE,
    baro_factor=0 * FACTOR,
    corrections={"c_polar": 0 * u.uGal, "c_vac": 0 * u.uGal},
)


def occupation(model="OLS", sampling=None, gradient=0.0):
    rng = np.random.default_rng(1023)
    drops = []
    for i in range(8):
        # Distinct trajectory covariances and heights at one common epoch.
        t = np.linspace(0.0, 0.21, 101)
        g = 9.81 + i * 2e-7
        z = (0.38 + i * 0.01) * t + 0.5 * g * t**2 + rng.normal(0.0, 1e-9, t.size)
        meta = dict(
            station="A",
            seance="s1" if i < 4 else "s2",
            azimuth="n",
            series=1,
            nn=i % 4 + 1,
            time=datetime(2025, 1, 1),
            accepted=i != 3,
            meter_height=0.9 if i < 4 else 1.05,
            lat=48,
            lon=15,
            height=250,
            xp=0.0,
            yp=0.0,
            pres=750 + i,
            baro_factor=0.3,
            temp=20.0,
            vac=0.001,
            aero_coeff=5.0,
        )
        drops.append(FreeFallDrop(t, z, meta=meta))
    project = GABLProject(drops)
    project.proc_drops(
        before=2,
        after=1,
        progress=False,
        model=model,
        light_sampling=sampling,
        gradient=gradient,
    )
    return project.reprocess()


@pytest.mark.parametrize(
    ("model", "schema"), [("OLS", None), ("RLM", None), ("OLS", "est"), ("RLM", "esd")]
)
def test_trajectory_covariance_and_light_sampling(model, schema):
    project = occupation(model, schema)
    result = project.estimate(FIT_ONLY)
    selected = project.drop_contributions.query("accepted")
    expected = []
    for key in selected.id:
        fit = project.fit_for(key)
        g = fit.results["g0"] * 1e-8
        v = fit.results["v0"]
        t = fit.results["drop_duration"]
        if schema == "est" or (schema is None and model == "RLM"):
            # Differentiate -3g(v+gT/2)/c analytically, in SI.
            dv = -3 * g / 299792458
            dg = -3 * (v + g * t) / 299792458
        else:
            # Central differences of just the ESD term avoid subtracting
            # full gravity values. The 1e-5 steps are in SI units.
            def light(speed, gravity, duration):
                return finite_speed_of_light_correction(
                    gravity * u.m / u.s**2,
                    speed * u.m / u.s,
                    duration * u.s,
                    schema="esd",
                ).to_value(u.m / u.s**2)

            h = 1e-5
            dv = (light(v + h, g, t) - light(v - h, g, t)) / (2 * h)
            dg = (light(v, g + h, t) - light(v, g - h, t)) / (2 * h)

        jac = np.array([dv, 1 + dg]) * 1e8
        expected.append(jac @ fit.stats_results.cov_params()[:2, :2] @ jac)

    # Allow roundoff in differentiating a correction about 1e-8 of g.
    w = selected.weight.to_numpy()
    np.testing.assert_allclose(
        result.drop_gravity.uncertainty.std.value**2, expected, rtol=1e-12
    )
    np.testing.assert_allclose(
        result.drop_gravity.covariance(result.gravity).value, w * expected, rtol=1e-12
    )
    np.testing.assert_allclose(
        result.uncertainty_budget.std.value**2, w**2 @ expected, rtol=1e-12
    )
    assert tuple(selected.id) == result.drop_ids
    assert result.statistical_error.value == project.occupation.final.err.item()
    assert result.gravity.nominal == project.gravity


def test_partial_budget_and_independent_or_shared_inputs():
    project = occupation()
    before = project.drop_contributions
    partial = project.estimate()
    known = project.estimate(FIT_ONLY)
    assert partial.uncertainty_budget.known_std == known.uncertainty_budget.std
    assert set(partial.uncertainty_budget.missing) == {
        "laser_scale",
        "clock_scale",
        "barometer",
        "baro_factor",
        "c_polar",
        "c_vac",
    }
    with pytest.raises(ValueError, match="Missing"):
        _ = partial.uncertainty_budget.std
    drops = partial.drop_gravity
    assert "c_vac" in (drops[0] - drops[1]).uncertainty.missing
    assert (drops[0] - drops[0]).uncertainty.std.value == 0

    clock = Quantity(1, uncertainty=5e-10, name="frequency")
    laser = Quantity(1, uncertainty=1e-9, name="wavelength")
    common = Quantity(0 * PRESSURE, uncertainty=0.2, name="offset")
    noise = Quantity(
        np.zeros(len(before)) * PRESSURE,
        uncertainty=np.arange(1, 9) / 100,
        name="noise",
    )
    reference = Quantity(0 * u.uGal, uncertainty=0.3, name="common model")
    inputs = UncertaintyInputs(
        clock_scale=clock,
        laser_scale=laser,
        barometer=common + noise,
        baro_factor=Quantity(0 * FACTOR, uncertainty=0.01, name="factor"),
        corrections={"c_vac": reference, "c_polar": -reference / 3},
        drop_ids=tuple(before.id),
        reference="Synthetic calibration",
    )
    result = project.estimate(inputs)
    table = result.uncertainty_budget.table().set_index("source")

    g = project.correction_summary["g"]
    d = project.correction_summary["c_dop"]
    weights = before.weight.to_numpy()
    # At fixed fringe count, the optical term scales as L²F³.
    assert table.loc["wavelength", "signed"] == pytest.approx(
        (g + 2 * d) * 1e-9, abs=1e-14
    )
    assert table.loc["frequency", "signed"] == pytest.approx(
        (2 * g + 3 * d) * 5e-10, abs=1e-14
    )
    assert table.loc["common model", "signed"] == pytest.approx(0.2, abs=1e-15)
    assert table.loc["offset", "signed"] == pytest.approx(0.06, abs=1e-15)
    assert table.loc["noise", "std"] == pytest.approx(
        0.003 * np.linalg.norm(weights * np.arange(1, 9)), abs=1e-16
    )
    assert table.loc["factor", "signed"] == pytest.approx(
        project.correction_summary["c_atm"] * 0.01 / 0.3, abs=1e-14
    )
    assert result.reference == "Synthetic calibration"
    pd.testing.assert_frame_equal(project.drop_contributions, before, check_exact=True)

    project.data = project.data.iloc[::-1].copy()
    after = project.estimate(inputs)
    np.testing.assert_allclose(
        after.uncertainty_budget.std.value,
        result.uncertainty_budget.std.value,
        rtol=1e-14,
    )
    assert after.drop_ids == result.drop_ids[::-1]
    assert after.group_ids == result.group_ids


def test_separate_vacuum_inputs_and_group_covariance():
    project = occupation()
    inputs = replace(
        FIT_ONLY,
        corrections={"c_polar": 0 * u.uGal},
        vacuum_pressure=Quantity(0 * PRESSURE, uncertainty=2e-8, name="gauge"),
        vacuum_coefficient=Quantity(0 * FACTOR, uncertainty=1e4, name="coefficient"),
    )
    estimate = project.estimate(inputs)
    table = estimate.uncertainty_budget.table().set_index("source")
    # The native pressure column is in 1e-5 mmHg.
    assert table.loc["gauge", "signed"] == pytest.approx(0.01, abs=1e-15)
    assert table.loc["coefficient", "signed"] == pytest.approx(0.0001, abs=1e-15)
    groups = estimate.group_gravity
    assert groups.covariance(groups).value[0, 1] == pytest.approx(
        0.01**2 + 0.0001**2, abs=1e-18
    )
    with pytest.raises(ValueError, match="only once"):
        project.estimate(replace(inputs, corrections=FIT_ONLY.corrections))


def test_transfer_coefficient_covariance_and_shared_setup():
    project = occupation()
    profile = VerticalGravityProfile(
        [5, -340, 12], station="A", height_datum="mark", height_range=(0.0, 1.4)
    )
    trial = project.transfer(height=1.3 * u.m, profile=profile, height_datum="mark")
    missing = trial.estimate(FIT_ONLY).uncertainty_budget.missing
    assert set(missing) == {"vertical profile", "setup s1", "setup s2"}
    cov = np.array([[4.0, -1.8], [-1.8, 1.0]])
    mark = Quantity(0 * u.mm, uncertainty=1, name="datum")
    inputs = replace(
        FIT_ONLY,
        profile_errors=Quantity(np.zeros(2) * u.uGal, covariance=cov, name="survey"),
        setup_errors=mark,
        target_error=mark,
    )
    estimate = trial.estimate(inputs)
    table = estimate.uncertainty_budget.table().set_index("source")
    rows = trial.drop_contributions
    h = rows.h_eff.to_numpy()
    w = rows.weight.to_numpy()
    design = w @ np.column_stack([1.3 - h, 1.3**2 - h**2])
    expected = np.sqrt(design @ cov @ design)
    # Shared datum shift cancels the linear coefficient completely.
    assert table.loc["survey", "std"] == pytest.approx(expected, abs=1e-14)
    assert table.loc["datum", "signed"] == pytest.approx(
        0.001 * 24 * (1.3 - w @ h), abs=1e-15
    )
    assert estimate.reference_height == 1.3 * u.m
    assert estimate.gravity.nominal == trial.gravity

    trial.add_quantity_column("h_eff", trial.quantity("h_eff") + 1 * u.mm)
    trial.reprocess()
    with pytest.raises(ValueError, match="effective heights"):
        trial.estimate(inputs)


def test_estimate_requires_complete_fit_and_valid_inputs():
    with pytest.raises(RuntimeError, match="fitted"):
        GABLProject().estimate()
    project = occupation()
    for settings in [
        UncertaintyInputs(laser_scale=0.99),
        UncertaintyInputs(barometer=Quantity(1 * PRESSURE)),
        UncertaintyInputs(corrections={"c_ocean": 1 * u.uGal}),
        UncertaintyInputs(vacuum_pressure=0 * PRESSURE),
        UncertaintyInputs(setup_errors=0 * u.mm),
        UncertaintyInputs(drop_ids=(("s1", 1, 1),) * 8),
        UncertaintyInputs(barometer=Quantity([0] * PRESSURE)),
    ]:
        with pytest.raises(ValueError):
            project.estimate(settings)
    with pytest.raises(ValueError, match="zero-gradient"):
        occupation(gradient=3e-6).estimate()
