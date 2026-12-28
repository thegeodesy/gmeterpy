"""Independent timing and covariance checks for external pressure records."""

import numpy as np
import pandas as pd
import pytest
from thegeodesy import u
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

from gmeterpy.meters.gabl import PressureSeries, UncertaintyInputs

MMHG = u.mmHg
START = pd.Timestamp("2025-01-01")
KNOTS = pd.date_range(START, periods=2, freq="1min")


def test_repeated_targets_and_covariance_from_three_shared_sources():
    samples = Quantity([740.0, 760.0] * MMHG, uncertainty=[2.0, 4.0])
    calibration = Quantity(0 * MMHG, uncertainty=0.3)
    series = PressureSeries(KNOTS, samples + calibration)
    seconds = [45, 15, 15, 0, 60]
    epochs = START + pd.to_timedelta(seconds, unit="s")
    aligned = series.align(epochs, max_gap=1 * u.min)
    w = np.array([[0.25, 0.75], [0.75, 0.25], [0.75, 0.25], [1, 0], [0, 1]])
    cov = np.diag([4.0, 16.0]) + 0.3**2

    np.testing.assert_array_equal(aligned.nominal.magnitude, [755, 745, 745, 740, 760])
    # Two matrix products and the sum of a shared calibration path.
    np.testing.assert_allclose(
        aligned.covariance(aligned).magnitude, w @ cov @ w.T, rtol=2e-15
    )
    np.testing.assert_allclose(
        aligned.covariance(samples).magnitude, w @ np.diag([4.0, 16.0]), atol=1e-15
    )
    assert (aligned[1] - aligned[2]).uncertainty.std.magnitude == 0

    again = series.align(epochs[::-1], max_gap=60 * u.s)
    np.testing.assert_array_equal((again[::-1] - aligned).uncertainty.std.magnitude, 0)


def test_utc_leap_second_and_exact_knots_beside_a_gap():
    times = Epoch.from_iso(
        ["2016-12-31T23:59:59", "2016-12-31T23:59:60", "2017-01-01T00:00:00"],
        scale="utc",
    )
    series = PressureSeries(times[[0, 2]], [990.0, 992.0] * u.hPa)
    values = series.align(times.to_scale("tai"), max_gap=2 * u.s)
    np.testing.assert_array_equal(values.nominal.magnitude, [990, 991, 992])

    with pytest.raises(ValueError, match="max_gap"):
        series.align(times, max_gap=1 * u.s)
    endpoints = series.align(times[[2, 0]], max_gap=1 * u.ns)
    np.testing.assert_array_equal(endpoints.nominal.magnitude, [992, 990])

    single = PressureSeries(times[:1], Quantity([740.0] * MMHG))
    exact = single.align(times[[0, 0]], max_gap=1 * u.s)
    assert exact.uncertainty.missing
    assert (exact[0] - exact[1]).uncertainty.std.magnitude == 0


def test_nanosecond_spacing_relative_to_distant_origin_and_timezone_conversion():
    local = pd.date_range("2025-01-01 08:00", periods=3, freq="ns", tz="Asia/Singapore")
    knots = local[::2].insert(0, pd.Timestamp("2000-01-01", tz=local.tz))
    series = PressureSeries(knots, [750.0, 751.0, 752.0] * MMHG)
    result = series.align(pd.date_range(START, periods=3, freq="ns"), max_gap=2 * u.ns)
    np.testing.assert_array_equal(result.nominal.magnitude, [751.0, 751.5, 752.0])
    with pytest.raises(ValueError, match="bracket"):
        series.align(local[-1:] + pd.Timedelta(nanoseconds=1), max_gap=5 * u.s)


def test_epoch_shape_and_interval_limits():
    for value in (2457754.5, [], [[2457754.5]]):
        with pytest.raises(ValueError, match="vector"):
            PressureSeries(Epoch(value, scale="tt"), [750] * MMHG)
    with pytest.raises(TypeError, match="Epoch"):
        PressureSeries(["2020-01-01"], [750] * MMHG)

    epochs = Epoch.from_iso(["1800-01-01", "2200-01-01"], scale="tt")
    with pytest.raises(ValueError, match="nanosecond range"):
        PressureSeries(epochs, [750, 751] * MMHG)


def test_invalid_samples_coverage_and_gap_limits():
    for times in [KNOTS[::-1], KNOTS[[0, 0]], pd.DatetimeIndex([START, pd.NaT])]:
        with pytest.raises(ValueError):
            PressureSeries(times, [1, 2] * MMHG)
    for values in [0 * u.hPa, [1, 0] * MMHG, [1, np.inf] * u.Pa, [1, 2] * u.m]:
        with pytest.raises(ValueError):
            PressureSeries(KNOTS, values)
    with pytest.raises(ValueError, match="unique"):
        PressureSeries(KNOTS, [1, 2] * MMHG, sample_ids=["a", "a"])
    series = PressureSeries(KNOTS, [1, 2] * MMHG)
    for gap in [0 * u.s, 0.1 * u.ns, -1 * u.min, np.inf * u.s, 1 * u.m]:
        with pytest.raises(ValueError):
            series.align(KNOTS, max_gap=gap)
    for gap in [1, None, [1] * u.s]:
        with pytest.raises(TypeError):
            series.align(KNOTS, max_gap=gap)
    with pytest.raises(ValueError, match="bracket"):
        series.align(KNOTS - pd.Timedelta(nanoseconds=1), max_gap=60 * u.s)


def test_alignment_trace_and_uncertainty_after_pressure_revision(fitted_project):
    project = fitted_project
    original = project.snapshot(
        UncertaintyInputs(barometer=Quantity(0 * MMHG, name="native"))
    )
    times = project.index[[0, -1]]
    sensor = Quantity([750.0, 750.0] * MMHG, uncertainty=[0.1, 0.2], name="external")
    series = PressureSeries(times, sensor, sample_ids=("a", "b"), reference="roof")
    revised = original.revise_pressure(
        series, max_gap=11 * u.s, reason="Reference sensor"
    )
    assert revised.gravity == original.gravity
    assert revised.inputs.barometer is None
    assert revised.record.added == revised.record.removed == ()

    result = revised.estimate()
    table = result.uncertainty_budget.table().set_index("source")
    assert "native" not in table.index
    fractions = np.repeat(np.arange(12) / 11, 2)
    w = np.array(result.weights)
    expected = 0.3 * np.hypot(0.1 * (w @ (1 - fractions)), 0.2 * (w @ fractions))
    assert table.loc["external", "std"] == pytest.approx(expected, abs=1e-15)

    trial = revised.project
    trace = trial.pressure_alignment
    assert tuple(trace.id) == result.input_ids
    # The final two targets match knot b exactly. Both IDs then point to b.
    right_weight = np.where(fractions == 1, 0, fractions)
    np.testing.assert_array_equal(trace.right_weight, right_weight)
    assert trace.reference.unique().tolist() == ["roof"]
    assert trace.left_id.iloc[0] == trace.right_id.iloc[0] == "a"
    assert trace.left_id.iloc[-1] == trace.right_id.iloc[-1] == "b"
    assert trace.gap_s.iloc[0] == 0 and trace.gap_s.iloc[2] == 11
    trace["right_weight"] = 9.0
    trial.data = trial.data.iloc[::-1].copy()
    np.testing.assert_array_equal(
        trial.pressure_alignment.right_weight, right_weight[::-1]
    )
    part = trial.split("seance")[0].reprocess()
    assert tuple(part.pressure_alignment.id) == part.estimate().input_ids
    assert part.pressure_series.sample_ids == ("a", "b")
    assert trial.revise_pressure(751 * MMHG).pressure_alignment is None
    assert original.project.pressure_series is None


def test_external_record_must_cover_exclusions_and_match_current_epochs(fitted_project):
    project = fitted_project
    original = project.drop_contributions
    times = project.index[[0, -1]]
    incomplete = PressureSeries(times[0:1], [750] * MMHG)
    with pytest.raises(ValueError, match="bracket"):
        project.revise_pressure(incomplete, max_gap=1 * u.min)
    series = PressureSeries(times, [750.0, 750.0] * MMHG)
    with pytest.raises(ValueError, match="max_gap"):
        project.revise_pressure(series, max_gap=10 * u.s)
    with pytest.raises(ValueError, match="drop_ids"):
        project.revise_pressure(series, max_gap=11 * u.s, drop_ids=tuple(original.id))
    with pytest.raises(ValueError, match="PressureSeries"):
        project.revise_pressure(750 * MMHG, max_gap=10 * u.s)
    pd.testing.assert_frame_equal(
        project.drop_contributions, original, check_exact=True
    )

    trial = project.revise_pressure(series, max_gap=11 * u.s)
    trial.data.index = trial.data.index + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="epochs changed"):
        trial.reprocess()
