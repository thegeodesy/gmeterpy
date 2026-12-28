"""Signed corrections, observed epochs and model inputs shared by all meters."""

import numpy as np
import pandas as pd
import pytest
from thegeodesy import u
from thegeodesy.referencing import Epoch

from gmeterpy.models import Measurement
from gmeterpy.models.tides import solid_earth_tide
from gmeterpy.survey import Readings, RelativeReadings


@pytest.fixture
def readings():
    # Two different observations share a time. The earliest is in the middle.
    index = pd.DatetimeIndex(
        ["2020-06-01T06:00:00", "2020-06-01T00:00:00", "2020-06-01T06:00:00"],
        name="time",
    )
    data = pd.DataFrame({"g": [10.0, 20.0, 30.0]}, index=index)
    return Readings(data, units={"g": u.uGal})


def test_only_changed_corrections_and_their_consumers_run(readings):
    calls = []

    def model(label, scale, x):
        calls.append(label)
        return x * scale

    readings.add_quantity_column("p", [1, 2, 3] * u.hPa)
    readings.set_correction(
        "c_atm", model, label="air", scale=2 * u.uGal / u.hPa, x="p"
    )
    readings.set_correction("c_adjust", model, label="gain", scale=0.1, x="c_atm")
    readings.set_correction("c_tide", model, label="tide", scale=1, x=3 * u.uGal)
    assert calls == ["air", "gain", "tide"]

    calls.clear()
    readings.add_quantity_column("p", [3, 2, 1] * u.hPa)
    assert calls == ["air", "gain"]
    np.testing.assert_allclose(readings.data.g_result, [19.6, 27.4, 35.2])

    calls.clear()
    readings.set_correction("c_atm", -5.0)
    assert calls == ["gain"]
    np.testing.assert_allclose(readings.data.g_result, [7.5, 17.5, 27.5])

    calls.clear()
    readings.del_correction("c_tide")
    assert calls == []
    np.testing.assert_allclose(readings.data.g_result, [4.5, 14.5, 24.5])
    np.testing.assert_array_equal(readings.data.g, [10, 20, 30])


def test_explicit_refresh_after_direct_input_edit(readings):
    readings.add_quantity_column("x", [1, 2, 3] * u.uGal)
    readings.set_correction("c_scale", lambda x: x * 2, x="x")
    readings.set_correction("c_extra", "c_scale")
    readings.data.loc[:, "x"] = [4, 5, 6]

    readings.refresh_corrections("c_scale")

    np.testing.assert_array_equal(readings.data.g_result, [26, 40, 54])
    with pytest.raises(KeyError):
        readings.refresh_corrections("unregistered")


@pytest.mark.parametrize(
    "values",
    [
        [1, 2, 3],
        np.array([1, 2, 3]),
        [10, 20, 30] * u.nm / u.s**2,
        pd.Series([1, 2, 3], index=[3, 5, 7]),
    ],
)
def test_positional_values_follow_observations_after_reordering_and_selection(
    readings, values
):
    readings.set_correction("c_a", values)
    readings.data = readings.data.iloc[[2, 0, 1]]

    readings.set_correction("c_b", 5.0)
    readings.refresh_corrections()
    np.testing.assert_allclose(readings.data.c_a, [3, 1, 2])

    readings.filter(15, 35, "g")
    readings.refresh_corrections()

    np.testing.assert_allclose(readings.data.c_a, [3, 2])
    np.testing.assert_allclose(readings.data.g_result, [38, 27])


def test_dated_series_interpolates_in_current_order(readings):
    grid = pd.date_range("2020-06-01", periods=2, freq="12h")
    values = pd.Series([10.0, -6.0], index=grid)

    readings.set_correction("c_external", values)
    np.testing.assert_array_equal(readings.data.c_external, [2, 10, 2])

    readings.data = readings.data.iloc[[1, 2]]
    readings.refresh_corrections()
    np.testing.assert_array_equal(readings.data.g_result, [30, 32])


def test_utc_binding_uses_current_rows_and_preserves_nanoseconds(readings):
    index = pd.DatetimeIndex(
        [
            "2020-01-02 08:00:00.000000001",
            "2020-01-02 07:59:59.999999999",
            "2020-01-02 08:00:00.000000001",
        ],
        tz="Asia/Kuala_Lumpur",
    )
    readings.data.index = index
    readings.data["time"] = index
    midnight = Epoch.from_iso("2020-01-02", scale="utc")

    def model(epochs):
        assert isinstance(epochs, Epoch) and epochs.scale == "utc"
        return (epochs - midnight).nanoseconds * u.uGal

    readings.set_correction("c_clock", model, epochs="time")
    np.testing.assert_array_equal(readings.data.c_clock, [1, -1, 1])

    readings.data = readings.data.iloc[[2, 1]]
    readings.refresh_corrections()
    np.testing.assert_array_equal(readings.data.c_clock, [1, -1])


def test_invalid_epochs_leave_existing_state_intact(readings):
    readings.data.index = pd.DatetimeIndex(["2020-01-01", pd.NaT, "2020-01-02"])
    before = readings.data.copy()

    with pytest.raises(ValueError, match="missing epochs"):
        readings.set_correction("c_test", lambda time: 0.0, time="time")

    pd.testing.assert_frame_equal(readings.data, before)
    assert "c_test" not in readings.corrections


def test_tide_model_receives_utc_and_retains_provenance(readings):
    readings.set_correction(
        "c_tide",
        solid_earth_tide,
        time="time",
        latitude=45 * u.deg,
        longitude=12 * u.deg,
        height=100 * u.m,
        earth_orientation="final",
    )

    tide = readings.measurement("c_tide")
    np.testing.assert_allclose(
        tide.quantity.magnitude,
        [11.82068271, -76.64710036, 11.82068271],
        atol=2e-6,
        rtol=0,
    )
    np.testing.assert_allclose(
        readings.data.g_result, readings.data.g + tide.quantity.magnitude
    )
    assert tide.metadata["earth_orientation"]["status"] == "final"
    assert len(tide.metadata["inputs_sha256"]["iers_b"]) == 64

    tide.metadata["earth_orientation"].clear()
    assert readings.metadata("c_tide")["earth_orientation"]["source"] == "IERS B"


def test_quantity_metadata_is_copied_on_input_and_removed_on_replacement(readings):
    source = [10, 20, 30] * u.nm / u.s**2
    source = Measurement(source, {"station": {"name": "A"}})
    readings.add_quantity_column("input", source)
    readings.set_correction("c_ref", "input")

    source.metadata["station"]["name"] = "B"
    original = readings.measurement("c_ref")
    assert original.quantity.units == u.uGal
    np.testing.assert_allclose(original.quantity.magnitude, [1, 2, 3])
    assert original.metadata == {"station": {"name": "A"}}

    readings.set_correction("c_ref", -1.0)
    assert not readings.metadata("c_ref")
    readings.del_correction("c_ref")
    assert "c_ref" not in readings.data and "c_ref" not in readings.units


@pytest.mark.parametrize("constructor", [True, False])
def test_scalar_correction_preserves_independent_metadata(readings, constructor):
    bias = 20 * u.nm / u.s**2
    bias = Measurement(bias, {"source": {"station": "A"}})

    if constructor:
        readings = Readings(
            readings.data, units=readings.units, corrections={"c_bias": (bias, {})}
        )
    else:
        readings.set_correction("c_bias", bias)
    bias.metadata["source"]["station"] = "B"
    readings.refresh_corrections()

    np.testing.assert_allclose(readings.data.c_bias, 2.0)
    assert readings.metadata("c_bias") == {"source": {"station": "A"}}


def test_model_failure_rolls_back_input_and_dependents(readings):
    def guard(x):
        if np.any(x < 0 * u.uGal):
            raise ValueError("outside model domain")
        return x / 10

    readings.add_quantity_column("x", [1, 2, 3] * u.uGal)
    readings.set_correction("c_input", "x")
    readings.set_correction("c_guard", guard, x="c_input")
    before = readings.data.copy()

    with pytest.raises(ValueError, match="outside model domain"):
        readings.add_quantity_column("x", -1 * u.mGal)
    pd.testing.assert_frame_equal(readings.data, before)
    assert readings.units["x"] == u.uGal

    with pytest.raises(ValueError, match="outside model domain"):
        readings.set_correction("c_input", -1 * u.uGal)
    pd.testing.assert_frame_equal(readings.data, before)
    assert readings.corrections["c_input"] == ("x", {})


@pytest.mark.parametrize("invalid", [[1, 2], np.ones((3, 1)), 1 * u.s, "missing"])
def test_invalid_replacement_preserves_values_and_metadata(readings, invalid):
    value = [1, 2, 3] * u.uGal
    value = Measurement(value, {"source": "imported"})
    readings.set_correction("c_model", value)
    before = readings.data.copy()

    with pytest.raises((KeyError, ValueError)):
        readings.set_correction("c_model", invalid)

    pd.testing.assert_frame_equal(readings.data, before)
    assert readings.metadata("c_model") == {"source": "imported"}
    readings.refresh_corrections()
    pd.testing.assert_frame_equal(readings.data, before)


def test_dependency_cycle_and_deleting_a_required_column(readings):
    readings.set_correction("c_first", 5.0)
    readings.set_correction("c_second", "c_first")
    before = readings.data.copy()

    with pytest.raises(ValueError, match="cycle"):
        readings.set_correction("c_first", "c_second")
    with pytest.raises(ValueError, match="depends"):
        readings.del_correction("c_first")
    pd.testing.assert_frame_equal(readings.data, before)

    readings.del_correction("c_first", drop=False)
    assert "c_first" in readings.data and "c_first" not in readings.corrections
    np.testing.assert_array_equal(readings.data.g_result, [15, 25, 35])


@pytest.mark.parametrize("name", ["g", "g_result"])
def test_cannot_replace_observations_or_total(readings, name):
    with pytest.raises(ValueError, match="Cannot replace"):
        readings.set_correction(name, -10.0)
    np.testing.assert_array_equal(readings.data.g_result, [10, 20, 30])


def test_relative_readings_keep_numeric_scale_and_self_columns():
    data = pd.DataFrame(
        {"sid": ["a", "a", "b"], "g": [100, 200, 300], "c_tide": [0.1, 0.2, np.nan]},
        index=pd.date_range("2020-01-01", periods=3, freq="min"),
    )
    rows = RelativeReadings(data, units={"g": u.mGal})
    np.testing.assert_allclose(rows.data.g_result, [100.1, 200.2, np.nan])

    rows.data["c_tide"] = [0.3, -0.7, 0.5]
    rows.set_correction("c_tide", "c_tide")
    rows.set_correction("c_bias", 120 * u.uGal)

    np.testing.assert_allclose(rows.data.g_result, [100.42, 199.42, 300.62])
    np.testing.assert_array_equal(rows.data.setup, [1, 1, 2])
    assert rows.quantity("c_bias").units == u.mGal


def test_imported_column_converted_once_to_declared_gravity_unit():
    index = pd.date_range("2020-01-01", periods=2, freq="min")
    data = pd.DataFrame({"g": [1.0, 2.0], "c_bias": [1000, 2000]}, index=index)
    rows = Readings(data, units={"g": u.mGal, "c_bias": u.uGal})

    rows.refresh_corrections()
    rows.set_correction("c_other", 1.5)
    rows.add_quantity_column("g", [2000, 1000] * u.uGal)

    assert rows.quantity("c_bias").units == u.mGal
    assert rows.quantity("g_result").units == u.mGal
    np.testing.assert_allclose(rows.data.c_bias, [1, 2])
    np.testing.assert_allclose(rows.data.g_result, [4.5, 4.5])


def test_no_feedback_from_corrected_gravity(readings):
    with pytest.raises(ValueError, match="cycle"):
        readings.set_correction("c_loop", "g_result")
    with pytest.raises(ValueError, match="cycle"):
        readings.set_correction("c_loop", lambda term: term, term="g_result")
    with pytest.raises(ValueError, match="cycle"):
        Readings(readings.data, corrections={"c_loop": ("g_result", {})})

    assert "c_loop" not in readings.corrections
    np.testing.assert_array_equal(readings.data.g_result, readings.data.g)


def test_masked_values_are_never_treated_as_observations(readings):
    masked = u.Quantity(np.ma.array([8, 9, 10], mask=[False, True, False]), u.uGal)
    with pytest.raises(ValueError, match="Masked"):
        readings.add_quantity_column("aux", masked)
    with pytest.raises(ValueError, match="Masked"):
        readings.set_correction("c_masked", masked)
    with pytest.raises(ValueError, match="Masked"):
        readings.set_correction("c_masked", np.ma.array([1, 2, 3], mask=[0, 0, 1]))

    assert "aux" not in readings.data and "c_masked" not in readings.corrections


def test_series_with_repeated_times_must_match_observation_order(readings):
    values = pd.Series([1, 2, 3], index=readings.index)
    readings.set_correction("c_unique", values)

    readings.data = readings.data.iloc[[2, 0, 1]]
    readings.refresh_corrections()

    np.testing.assert_array_equal(readings.data.c_unique, [3, 1, 2])
    with pytest.raises(ValueError, match="Repeated sample epochs"):
        readings.set_correction("c_ambiguous", values)


def test_split_preserves_active_terms_and_does_not_evaluate_again(readings):
    calls = []

    def offset():
        calls.append(True)
        return 2.0

    readings.data["sid"] = ["a", "b", "a"]
    readings.set_correction("c_old", 100.0)
    readings.del_correction("c_old", drop=False)
    bias = [1, 2, 3] * u.uGal
    bias = Measurement(bias, {"source": "saved"})
    readings.set_correction("bias", bias)
    readings.set_correction("offset", offset)

    first, second = readings.split("sid")
    first.set_correction("bias", 5.0)

    assert calls == [True]
    assert "c_old" in first.data and "c_old" not in first.corrections
    assert second.metadata("bias") == {"source": "saved"}
    np.testing.assert_array_equal(first.data.g_result, [17, 37])
    np.testing.assert_array_equal(second.data.g_result, [24])
    np.testing.assert_array_equal(readings.data.g_result, [13, 24, 35])


def test_measurement_and_metadata_copies_are_independent(readings):
    values = [1.0, 2.0, 3.0] * u.uGal
    record = {"source": {"file": "a"}}
    correction = Measurement(values, record)
    values[0] = 10 * u.uGal
    record["source"]["file"] = "b"
    readings.set_correction("c_bias", correction)

    copied = readings.measurement("c_bias")
    copied.quantity[0] = 20 * u.uGal
    copied.metadata["source"]["file"] = "c"
    readings.metadata("c_bias")["source"].clear()
    readings.refresh_corrections()

    assert readings.metadata("c_bias") == {"source": {"file": "a"}}
    np.testing.assert_array_equal(
        readings.quantity("c_bias").magnitude, [1.0, 2.0, 3.0]
    )
    with pytest.raises(KeyError):
        readings.metadata("missing")
    with pytest.raises(TypeError, match="physical"):
        Measurement(2.0)
    with pytest.raises(TypeError, match="metadata"):
        Measurement(values, [])
