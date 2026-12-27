"""Conditional GABL budgets with controlled calibration and fit errors."""

from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.meters.freefall import FreeFallDrop, finite_speed_of_light_correction
from gmeterpy.meters.gabl import GABLProject, GABLRevision, UncertaintyInputs
from gmeterpy.models import Measurement, VerticalGravityProfile

PRESSURE = u.mmHg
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
                ).quantity.m_as(u.m / u.s**2)

            h = 1e-5
            dv = (light(v + h, g, t) - light(v - h, g, t)) / (2 * h)
            dg = (light(v, g + h, t) - light(v, g - h, t)) / (2 * h)

        jac = np.array([dv, 1 + dg]) * 1e8
        expected.append(jac @ fit.stats_results.cov_params()[:2, :2] @ jac)

    # Allow roundoff in differentiating a correction about 1e-8 of g.
    w = selected.weight.to_numpy()
    np.testing.assert_allclose(
        result.drop_gravity.uncertainty.std.magnitude**2, expected, rtol=1e-12
    )
    np.testing.assert_allclose(
        result.drop_gravity.covariance(result.gravity).magnitude,
        w * expected,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        result.uncertainty_budget.std.magnitude**2, w**2 @ expected, rtol=1e-12
    )
    assert tuple(selected.id) == result.drop_ids
    assert result.statistical_error.magnitude == project.occupation.final.err.item()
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
    assert (drops[0] - drops[0]).uncertainty.std.magnitude == 0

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
        after.uncertainty_budget.std.magnitude,
        result.uncertainty_budget.std.magnitude,
        rtol=1e-14,
    )
    assert after.drop_ids == result.drop_ids[::-1]
    assert after.group_ids == result.group_ids


def test_barometric_sensitivity_replays_the_native_pressure_scale(fitted_project):
    from gmeterpy.models.atmosphere import normal_pressure

    factor = Quantity(0 * FACTOR, uncertainty=1, name="admittance")
    estimate = fitted_project.estimate(replace(FIT_ONLY, baro_factor=factor))
    table = estimate.drop_gravity[0].uncertainty.table().set_index("source")

    # Versions 1–4 used a single reciprocal conversion from Pa to mmHg.
    # The signed response must survive an exact replay of those files.
    pressure_pa = normal_pressure(fitted_project.quantity("height")).m_as(u.Pa)
    expected = 750.0 - pressure_pa[0] * (1.0 / 133.322387415)
    assert table.loc["admittance", "signed"] == expected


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
    assert groups.covariance(groups).magnitude[0, 1] == pytest.approx(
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


def test_nonzero_gradient_replay_remains_nominal(tmp_path):
    revision = occupation(gradient=3e-6).snapshot()
    path = tmp_path / "gradient.gabl"
    revision.save(path)

    replay = GABLRevision.load(path).replay()

    assert replay.matches, replay.differences
    assert replay.project.gravity == revision.gravity
    assert replay.estimate is None


def test_shared_offset_and_independent_calibrations():
    project = occupation()
    original = project.estimate()
    pressure = original.pressure
    increment = Quantity(0 * u.hPa, uncertainty=0.2, name="calibration")
    trial = project.revise_pressure(pressure + increment, drop_ids=original.input_ids)
    difference = trial.estimate().compare(original)

    # The same fitted drops, original readings and unresolved common terms
    # cancel. A new common offset is visible once, even with 7 accepted drops.
    assert difference.gravity.nominal == 0 * u.uGal
    expected = (0.2 * u.hPa).m_as(PRESSURE) * 0.3
    assert difference.uncertainty_budget.std.magnitude == pytest.approx(
        expected, abs=1e-15
    )
    assert not difference.drop_changes.change.any()
    assert "barometer" in trial.estimate().uncertainty_budget.missing

    repeated = trial.revise_pressure(pressure + increment).estimate()
    assert repeated.compare(trial.estimate()).uncertainty_budget.std.magnitude == 0
    other = Quantity(0 * u.hPa, uncertainty=0.2, name="calibration")
    independent = trial.revise_pressure(pressure + other).estimate()
    delta = independent.compare(repeated)
    assert delta.uncertainty_budget.std.magnitude == pytest.approx(
        np.sqrt(2) * expected, abs=1e-15
    )
    unresolved = trial.revise_pressure(Quantity(pressure.nominal, name="new sensor"))
    assert (
        "new sensor"
        in unresolved.estimate().compare(original).uncertainty_budget.missing
    )


def test_calibration_only_revision_keeps_the_fits_and_nominal_gravity():
    project = occupation()
    clock = Quantity(1, uncertainty=1e-9, name="clock")
    first = UncertaintyInputs(clock_scale=clock)
    second = replace(first, clock_scale=Quantity(1, uncertainty=5e-10, name="clock"))
    difference = project.estimate(second).compare(project.estimate(first))

    g = project.correction_summary["g"]
    d = project.correction_summary["c_dop"]
    expected = (2 * g + 3 * d) * np.hypot(5e-10, 1e-9)
    assert difference.gravity.nominal.magnitude == 0
    assert difference.uncertainty_budget.std.magnitude == pytest.approx(
        expected, abs=1e-14
    )
    assert (
        project.copy()
        .estimate(first)
        .compare(project.estimate(first))
        .uncertainty_budget.std.magnitude
        == 0
    )


def test_paired_pressure_replacement_by_id_survives_changes_of_order_and_split():
    project = occupation()
    ids = tuple(project.drop_results.id)
    # All eight epochs coincide. Only the IDs can distinguish observations.
    values = np.arange(998.0, 1006.0)
    std = np.arange(1, 9) * 0.1
    inputs = Quantity(values * u.hPa, uncertainty=std, name="readout")
    offset = Quantity(0 * u.hPa, uncertainty=0.2, name="zero")
    revised = project.revise_pressure(
        inputs[::-1] + offset, drop_ids=ids[::-1], baro_factor=0.3 * u.uGal / u.hPa
    )
    settings = replace(FIT_ONLY, barometer=None, baro_factor=None)
    estimate = revised.estimate(settings)
    w = np.array(estimate.weights)
    table = estimate.uncertainty_budget.table().set_index("source")

    np.testing.assert_array_equal(revised.quantity("pres").magnitude, values)
    # Allow two rounding steps for the hPa to mmHg round trip.
    tolerance = 2 * np.finfo(float).eps
    np.testing.assert_allclose(
        estimate.pressure.nominal.m_as(u.hPa), values, rtol=tolerance
    )
    assert table.loc["readout", "std"] == pytest.approx(
        np.linalg.norm(0.3 * w * std), abs=1e-15
    )
    assert table.loc["zero", "signed"] == pytest.approx(0.06, abs=1e-15)
    assert estimate.input_ids == ids
    assert estimate.weights[3] == 0

    revised.data = revised.data.iloc[::-1].copy()
    reversed_result = revised.estimate(settings)
    assert reversed_result.input_ids == ids[::-1]
    comparison = reversed_result.compare(estimate)
    assert comparison.uncertainty_budget.std.magnitude == pytest.approx(0, abs=1e-15)
    assert not comparison.drop_changes.change.any()

    parts = revised.split("seance")
    part = parts[0].reprocess().estimate(settings)
    np.testing.assert_allclose(
        part.pressure.nominal.m_as(u.hPa), values[3::-1], rtol=tolerance
    )
    # The first session still shares its fit and sensor sources with the full run.
    start = estimate.input_ids.index(part.input_ids[0])
    assert (part.pressure[0] - estimate.pressure[start]).uncertainty.std.magnitude == 0
    with pytest.raises(ValueError, match="same fitted"):
        part.compare(estimate)


def test_change_of_coefficient_retains_pressure_and_height_sources():
    project = occupation()
    profile = VerticalGravityProfile(
        [0, -300], station="A", height_datum="mark", height_range=(0, 1.4)
    )
    target = project.transfer(height=1.3 * u.m, profile=profile, height_datum="mark")
    offset = Quantity(0 * PRESSURE, uncertainty=0.2, name="sensor")
    first = target.revise_pressure(project.quantity("pres") + offset)
    revised = first.revise_pressure(baro_factor=0.4 * FACTOR)
    inputs = replace(
        FIT_ONLY,
        barometer=None,
        baro_factor=None,
        profile_errors=Quantity([0] * u.uGal, uncertainty=2.0, name="profile"),
        setup_errors=0 * u.mm,
    )
    before = first.estimate(replace(inputs, baro_factor=0 * FACTOR))
    after = revised.estimate(inputs)
    delta = after.compare(before)
    report = delta.uncertainty_budget.table().set_index("source")

    assert after.reference_height == before.reference_height == 1.3 * u.m
    assert report.loc["sensor", "signed"] == pytest.approx(0.02, abs=1e-15)
    assert after.height_datum == "mark"
    assert after.station == "A"
    assert delta.gravity.nominal == revised.gravity - first.gravity
    assert delta.drop_changes.change.sum() == pytest.approx(
        delta.gravity.nominal.magnitude, abs=5e-7
    )
    assert delta.drop_changes.weight_effect.abs().sum() > 0

    # Cross-covariance with the original solution reduces the variance.
    v1, v2 = [x.uncertainty_budget.std.magnitude**2 for x in (before, after)]
    cov = before.gravity.covariance(after.gravity).magnitude
    assert cov > 0
    assert delta.uncertainty_budget.std.magnitude**2 == pytest.approx(
        v1 + v2 - 2 * cov, abs=2e-14
    )

    other = revised.transfer(height=1.2 * u.m).estimate(inputs)
    shift = other.compare(after)
    # Both levels use the same fitted profile, whose gradient has u = 2 µGal/m.
    assert shift.gravity.nominal.magnitude == pytest.approx(30, abs=5e-7)
    assert shift.uncertainty_budget.std.magnitude == pytest.approx(0.2, abs=2e-15)


def test_revision_rescreens_from_original_decisions_and_traces_entries():
    project = occupation().reprocess(sigma=1.5, reject_by="seance", mean_by="azimuth")
    pressure = project.quantity("pres")
    initial = pressure.copy()
    initial[0] += 1000 * PRESSURE
    first = project.revise_pressure(initial)
    previous = first.drop_contributions
    updated = pressure.copy()
    updated[2] += 1000 * PRESSURE

    second = first.revise_pressure(updated)
    # Independent reduction from the original fits, with the settings explicit.
    direct = project.copy()
    direct.add_quantity_column("pres", updated)
    direct.reprocess(sigma=1.5, reject_by="seance", mean_by="azimuth")

    assert previous.accepted.tolist()[:4] == [False, True, True, False]
    assert second.drop_results.accepted.tolist()[:4] == [True, True, False, False]
    pd.testing.assert_frame_equal(
        second.drop_contributions, direct.drop_contributions, check_exact=True
    )
    pd.testing.assert_frame_equal(first.drop_contributions, previous, check_exact=True)
    assert first.fit_for(previous.id.iloc[0]).model._meta["accepted"] is False

    inputs = replace(FIT_ONLY, barometer=None)
    baseline = first.estimate(inputs)
    trial = second.estimate(inputs)
    difference = trial.compare(baseline)
    changes = difference.drop_changes
    np.testing.assert_array_equal(changes.accepted_before, previous.accepted)
    np.testing.assert_array_equal(changes.accepted_after, second.drop_results.accepted)
    assert not changes.value_effect.any()
    assert changes.change.iloc[3] == 0
    assert changes.weight_effect.sum() == pytest.approx(
        difference.gravity.nominal.magnitude, abs=5e-7
    )
    changes["change"] = np.nan
    assert difference.drop_changes.change.notna().all()

    # Reuse each fit dispersion with its signed change in occupation weight.
    all_drops = project.estimate(FIT_ONLY)
    variance = all_drops.drop_gravity.uncertainty.std.magnitude**2
    dw = (changes.weight_after - changes.weight_before).to_numpy()[
        project.data.accepted
    ]
    assert difference.uncertainty_budget.std.magnitude**2 == pytest.approx(
        dw**2 @ variance, rel=2e-14
    )


def test_replacement_sources_are_checked_even_when_the_model_name_is_unchanged():
    project = occupation()
    other = occupation()
    with pytest.raises(ValueError, match="same fitted"):
        other.estimate().compare(project.estimate())

    changed = project.copy()
    changed.set_correction("c_polar", project.quantity("c_polar"))
    result = changed.reprocess().estimate()
    comparison = result.compare(project.estimate())
    assert comparison.gravity.nominal.magnitude == 0
    assert comparison.uncertainty_budget.missing == ("c_polar", "c_polar")

    sensor = Quantity(750 * PRESSURE, uncertainty=0.1, name="sensor")
    trial = project.revise_pressure(sensor)
    original = trial.estimate()
    replacement = trial.copy()
    replacement.add_quantity_column(
        "pres", Measurement(trial.quantity("pres"), {"sensor": "replacement"})
    )
    same = replacement.reprocess().estimate()
    assert same.gravity.nominal == original.gravity.nominal
    assert replacement.metadata("pres") == {"sensor": "replacement"}
    assert "barometer" in same.uncertainty_budget.missing
    assert "sensor" not in same.uncertainty_budget.table().source.values

    trial.add_quantity_column("pres", 760 * PRESSURE)
    updated = trial.reprocess().estimate()
    assert "barometer" in updated.uncertainty_budget.missing
    assert "sensor" not in updated.uncertainty_budget.table().source.values
    assert "sensor" in original.uncertainty_budget.table().source.values


def test_comparison_requires_consistent_station_and_recorded_datum():
    project = occupation()
    project.data["height_datum"] = "mark"
    before = project.reprocess().estimate()
    assert before.height_datum == "mark"

    other = project.copy()
    other.data["height_datum"] = "floor"
    with pytest.raises(ValueError, match="datums differ"):
        other.reprocess().estimate().compare(before)
    other.meta["height_datum"] = "mark"
    with pytest.raises(ValueError, match="Conflicting"):
        other.estimate()

    renamed = project.copy()
    renamed.data["station"] = "B"
    with pytest.raises(ValueError, match="stations differ"):
        renamed.reprocess().estimate().compare(before)


def test_invalid_pressure_revisions_leave_original_drop_review_intact():
    project = occupation().reprocess(sigma=1.5, reject_by="azimuth")
    previous = project.drop_contributions
    pressure = project.quantity("pres")
    ids = tuple(previous.id)

    with pytest.raises(RuntimeError, match="fitted"):
        GABLProject().revise_pressure(pressure)
    with pytest.raises(TypeError, match="units"):
        project.revise_pressure(750)
    for kwargs in [
        {},
        dict(pressure=0 * PRESSURE),
        dict(pressure=1 * u.m),
        dict(pressure=np.nan * u.hPa),
        dict(pressure=pressure[:-1]),
        dict(pressure=pressure, drop_ids=(*ids[:-1], ids[0])),
        dict(pressure=pressure, drop_ids=(*ids[:-1], ("other", 1, 1))),
        dict(baro_factor=0.3 * u.uGal),
    ]:
        with pytest.raises(ValueError):
            project.revise_pressure(**kwargs)

    # A late failure in averaging must leave the old fits and flags intact.
    changed = pressure.copy()
    changed[:2] += 1200 * PRESSURE
    with pytest.raises(ValueError, match="only one accepted"):
        project.revise_pressure(changed)
    pd.testing.assert_frame_equal(
        project.drop_contributions, previous, check_exact=True
    )

    pressure = Measurement(pressure, {"sensor": "auxiliary"})
    revised = project.revise_pressure(pressure)
    pressure.metadata["sensor"] = "other"
    assert revised.metadata("pres") == {"sensor": "auxiliary"}
    with pytest.raises(ValueError, match="revised input only"):
        revised.estimate(FIT_ONLY)
    revised.data["pres"] += 1.0
    revised.refresh_corrections("c_atm")
    with pytest.raises(ValueError, match="revise_pressure"):
        revised.reprocess().estimate()

    for remove in (True, False):
        copy = project.copy()
        if remove:
            copy.del_correction("c_atm")
        else:
            copy.set_correction("c_atm", 3 * u.uGal)
        copy.reprocess()
        with pytest.raises(ValueError, match="built-in"):
            copy.revise_pressure(pressure)


def test_fitted_occupation_migration_baseline():
    """Replay a seeded OLS occupation before rounding any intermediate results."""
    project = occupation(sampling="est")
    common = Quantity(0 * u.uGal, uncertainty=2, name="calibration")
    inputs = replace(FIT_ONLY, corrections={"c_vac": common, "c_polar": -common / 4})

    estimate = project.estimate(inputs)
    rows = project.drop_contributions

    # Fixed reference from the pre-migration OLS reduction. Compare offsets
    # to 981 Gal in µGal. Allow 0.001 µGal for platform differences in the
    # trajectory solve and 2 ppm absolute in the resulting drop weights.
    assert rows.accepted.tolist() == [True] * 3 + [False] + [True] * 4
    assert estimate.drop_ids == tuple(
        (session, 1, i)
        for session, count in [("s1", 3), ("s2", 4)]
        for i in range(1, count + 1)
    )
    np.testing.assert_allclose(
        rows.g_result - 981000000,
        [
            -10.675286,
            2.477460,
            24.170620,
            45.656889,
            74.341786,
            82.781605,
            121.884454,
            144.065761,
        ],
        rtol=0,
        atol=0.001,
    )
    np.testing.assert_allclose(
        rows.weight, [0.241199669] * 3 + [0] + [0.069100249] * 4, rtol=0, atol=2e-6
    )
    np.testing.assert_allclose(
        project.correction_summary.loc[["c_atm", "c_dop", "c_vac", "c_polar"]],
        [4.350546, -14.163555, 0.005, 0],
        rtol=0,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        estimate.gravity.nominal.m_as(u.uGal) - 981000000,
        33.087124,
        rtol=0,
        atol=0.001,
    )

    # One calibration enters twice with opposite signs. Its covariance
    # with gravity is (1 - 1/4) * 2² µGal², independent of the OLS fit.
    np.testing.assert_allclose(
        estimate.gravity.covariance(common).m_as(u.uGal**2), 3, rtol=0, atol=1e-13
    )
    np.testing.assert_allclose(
        estimate.uncertainty_budget.std.m_as(u.uGal),
        np.hypot(2.772359, 1.5),
        rtol=0,
        atol=0.001,
    )
