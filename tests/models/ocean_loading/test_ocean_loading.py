"""Gravity harmonics at UTC epochs, with a synthetic station."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time
from astropy.utils import iers

from gmeterpy.core.readings import Readings
from gmeterpy.models.ocean_loading import OceanLoadingHarmonics, ocean_loading

STATION = OceanLoadingHarmonics(
    point="A",
    latitude_deg=48,
    longitude_deg=15,
    height_above_sea_m=250,
    model="Synthetic",
    method="Test response",
    mass_policy="native",
    constituents=("Q1", "O1", "P1", "K1", "N2", "M2", "S2", "K2", "MM", "MF"),
    coefficients_uGal=(
        0.1 + 0.5j,
        0.2 - 0.45j,
        0.3 + 0.4j,
        0.4 - 0.35j,
        0.5 + 0.3j,
        0.6 - 0.25j,
        0.7 + 0.2j,
        0.8 - 0.15j,
        0.9 + 0.1j,
        1 - 0.05j,
    ),
)


def test_ten_waves_across_a_leap_second(monkeypatch):
    # pyTMD 3.1.0 predict.ocean_load.time_series, FES modulation, TT−UT1
    # in days from Astropy IERS B (astropy-iers-data 0.2026.12.21.0.35.56).
    epochs = Time(
        [
            "2000-01-01T00:00:00",
            "2016-12-31T23:59:59",
            "2016-12-31T23:59:60",
            "2017-01-01T00:00:00",
            "2020-06-01T12:00:00.125",
            "2020-06-02T00:00:00",
        ]
    )
    expected = [
        -1.105966987749,
        -0.566689121158,
        -0.566681551524,
        -0.566673972987,
        -1.981851767744,
        -2.043068480961,
    ]
    epochs.delta_ut1_utc = 0.9
    monkeypatch.setattr(
        iers.IERS_Auto, "open", lambda *a, **kw: pytest.fail("network lookup")
    )

    result = ocean_loading(epochs, STATION)

    np.testing.assert_allclose(result.to_value(u.uGal), expected, atol=2e-9, rtol=0)
    np.testing.assert_array_equal(epochs.delta_ut1_utc, 0.9)
    assert result.info.meta["earth_orientation"]["source"] == "IERS B"
    assert result.info.meta["constituents"] == STATION.constituents
    assert result.info.meta["nodal"] == "FES"
    json.dumps(result.info.meta, allow_nan=False)


def test_solar_semidiurnal_sign_phase_and_time_order():
    # S2 has no nodal modulation. Its Greenwich argument runs twice per
    # UT1 day and z = 2 - 3i represents the effect 2 cos(G) + 3 sin(G).
    station = replace(STATION, constituents=("S2",), coefficients_uGal=(2 - 3j,))
    epochs = Time(["2020-06-02T00:00:00", "2020-06-01T03:00:00", "2020-06-02T00:00:00"])
    with iers.conf.set_temp("auto_download", False):
        epochs.delta_ut1_utc = iers.IERS_B.open(iers.IERS_B_FILE).ut1_utc(epochs)
        phase = 4 * np.pi * (epochs.ut1.mjd % 1)
    expected = -2 * np.cos(phase) - 3 * np.sin(phase)

    values = ocean_loading(epochs, station)
    single = ocean_loading(epochs[1], station)

    np.testing.assert_allclose(values.value, expected, atol=2e-10, rtol=0)
    assert single.isscalar and single.unit == u.uGal
    assert single.value == pytest.approx(expected[1], abs=2e-10)
    assert values[0] == values[2]


def test_solar_semiannual_argument_at_j2000():
    # At TT J2000 the ASTRO5 mean solar longitude h is 280.4662556°.
    # Ssa has argument 2h and no nodal modulation.
    epoch = Time("2000-01-01T11:58:55.816", scale="utc")
    ssa = replace(STATION, constituents=("SSA",), coefficients_uGal=(2 - 3j,))
    phase = np.deg2rad(2 * 280.4662556)
    expected = -2 * np.cos(phase) - 3 * np.sin(phase)

    result = ocean_loading(epoch, ssa)

    assert result.to_value(u.uGal) == pytest.approx(expected, abs=1e-10)
    assert result.info.meta["constituents"] == ("SSA",)


def test_register_as_one_correction_in_observation_units():
    times = pd.date_range("2020-06-01", periods=3, freq="6h")
    data = pd.DataFrame({"g": 20.0, "c_tide": -1.0}, index=times)
    unit = u.nm / u.s**2
    rows = Readings(data, units={"g": unit, "c_tide": unit})
    expected = ocean_loading(rows.time, STATION).to_value(unit)

    rows.set_correction("c_ocean", ocean_loading, time="time", harmonics=STATION)
    rows.refresh_corrections("c_ocean")

    np.testing.assert_allclose(rows.data.g_result, 19 + expected)
    assert rows.quantity("c_ocean").info.meta["point"] == "A"


@pytest.mark.parametrize(
    "changes",
    [
        {"point": ""},
        {"model": " "},
        {"latitude_deg": None},
        {"latitude_deg": 91},
        {"longitude_deg": -181},
        {"height_above_sea_m": np.inf},
        {"recorded_elevation_m": np.nan},
        {"constituents": (), "coefficients_uGal": ()},
        {"constituents": ("M2", "M2"), "coefficients_uGal": (1, 2)},
        {"constituents": ("SA",), "coefficients_uGal": (1,)},
        {"constituents": ("M2",), "coefficients_uGal": (True,)},
        {"constituents": ("M2",), "coefficients_uGal": (1 * u.m,)},
        {"constituents": ("M2",), "coefficients_uGal": (complex(1, np.nan),)},
        {"coefficients_uGal": (1,)},
        {"source_sha256": (("atlas", "unknown"),)},
        {"attribution": "source"},
        {"attribution": ("invalid\ncredit",)},
    ],
)
def test_invalid_station(changes):
    with pytest.raises(ValueError):
        replace(STATION, **changes)


def test_invalid_epochs_and_input():
    masked = Time(["2020-01-01"])
    masked[0] = np.ma.masked
    for epochs in (
        masked,
        Time([], format="mjd"),
        Time([[59000]], format="mjd"),
        Time("2020-01-01", scale="tt"),
        [59000],
    ):
        with pytest.raises(ValueError, match="UTC"):
            ocean_loading(epochs, STATION)

    with pytest.raises(TypeError, match="OceanLoadingHarmonics"):
        ocean_loading(Time("2020-01-01"), {"M2": 1})
