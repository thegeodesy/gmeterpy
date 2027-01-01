"""Gravity harmonics at UTC epochs, with a synthetic station."""

import json
from dataclasses import replace
from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest
from thegeodesy import u
from thegeodesy.referencing import Epoch

from gmeterpy.io import BLQTable, read_blq, write_blq
from gmeterpy.models.ocean_loading import OceanLoadingHarmonics, ocean_loading
from gmeterpy.models.ocean_loading._admittance import _expand
from gmeterpy.models.ocean_loading._prediction import _predict
from gmeterpy.survey import Readings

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
    epochs = Epoch.from_iso(
        [
            "2000-01-01T00:00:00",
            "2016-12-31T23:59:59",
            "2016-12-31T23:59:60",
            "2017-01-01T00:00:00",
            "2020-06-01T12:00:00.125",
            "2020-06-02T00:00:00",
        ],
        scale="utc",
    )
    expected = [
        -1.105966987749,
        -0.566689121158,
        -0.566681551524,
        -0.566673972987,
        -1.981851767744,
        -2.043068480961,
    ]
    parts = epochs.jd1.copy(), epochs.jd2.copy()
    monkeypatch.setattr(
        "socket.create_connection", lambda *a, **kw: pytest.fail("network lookup")
    )

    result = ocean_loading(epochs, STATION)

    np.testing.assert_allclose(
        result.quantity.m_as(u.uGal), expected, atol=2e-9, rtol=0
    )
    np.testing.assert_array_equal((epochs.jd1, epochs.jd2), parts)
    assert result.metadata["earth_orientation"]["source"] == "IERS B"
    assert result.metadata["constituents"] == STATION.constituents
    assert result.metadata["nodal"] == "FES"
    json.dumps(result.metadata, allow_nan=False)


def test_resolved_solar_semidiurnal_arguments():
    # One eighth of a UT1 day advances S2 by a quarter cycle.
    station = replace(STATION, constituents=("S2",), coefficients_uGal=(2 - 3j,))
    ut1 = np.array([59000.125, 59000.0, 59000.25])
    delta = np.full(3, 69.0 / 86400)

    values, count, nodal, digest = _predict(ut1, delta, station, "off")

    np.testing.assert_allclose(values, [-3, -2, 2], atol=2e-10, rtol=0)
    assert (count, nodal, digest) == (1, "FES", None)


def test_solar_semidiurnal_sign_phase_and_time_order():
    # S2 has no nodal modulation. Its Greenwich argument runs twice per
    # UT1 day and z = 2 - 3i represents the effect 2 cos(G) + 3 sin(G).
    station = replace(STATION, constituents=("S2",), coefficients_uGal=(2 - 3j,))
    epochs = Epoch.from_iso(
        ["2020-06-02T00:00:00", "2020-06-01T03:00:00", "2020-06-02T00:00:00"],
        scale="utc",
    )
    # C04 midnight offsets in seconds on 1 and 2 June 2020.
    dut1 = np.interp(epochs.mjd, [59001, 59002], [-0.2546473, -0.2552647])
    phase = 4 * np.pi * ((epochs.mjd + dut1 / 86400) % 1)
    expected = -2 * np.cos(phase) - 3 * np.sin(phase)

    values = ocean_loading(epochs, station)
    single = ocean_loading(epochs[1], station)

    np.testing.assert_allclose(values.quantity.magnitude, expected, atol=2e-10, rtol=0)
    assert single.quantity.ndim == 0 and single.quantity.units == u.uGal
    assert single.quantity.magnitude == pytest.approx(expected[1], abs=2e-10)
    assert values.quantity[0] == values.quantity[2]


def test_solar_semiannual_argument_at_j2000():
    # At TT J2000 the ASTRO5 mean solar longitude h is 280.4662556°.
    # Ssa has argument 2h and no nodal modulation.
    epoch = Epoch.from_iso("2000-01-01T11:58:55.816", scale="utc")
    ssa = replace(STATION, constituents=("SSA",), coefficients_uGal=(2 - 3j,))
    phase = np.deg2rad(2 * 280.4662556)
    expected = -2 * np.cos(phase) - 3 * np.sin(phase)

    result = ocean_loading(epoch, ssa)

    assert result.quantity.m_as(u.uGal) == pytest.approx(expected, abs=1e-10)
    assert result.metadata["constituents"] == ("SSA",)


@pytest.mark.parametrize(
    ("mode", "expected", "count"),
    [
        ("short", [-1.096683, 0.047883, 0.047920, 0.047956, -2.258478, 1.297573], 265),
        ("full", [-0.531956, 0.382437, 0.382474, 0.382512, -1.517648, 3.020242], 342),
    ],
)
def test_admittance_against_independent_station_expansion(mode, expected, count):
    # SPOTL 3.3.0.2 admint at 2020-04-01, exact supplied knots restored.
    # Rephase with ASTRO5 TT and IERS B UT1 at the UTC epochs below. For
    # short periods add Mm and Mf with FES modulation. Allow for the
    # reference's rounded potential heights and single-precision spline.
    epochs = Epoch.from_iso(
        [
            "2000-01-01T00:00:00",
            "2016-12-31T23:59:59",
            "2016-12-31T23:59:60",
            "2017-01-01T00:00:00",
            "2020-06-01T12:00:00.125",
            "2024-06-22T16:23:01.104",
        ],
        scale="utc",
    )
    parts = epochs.jd1.copy(), epochs.jd2.copy()

    result = ocean_loading(epochs, STATION, admittance=mode)

    np.testing.assert_allclose(
        result.quantity.m_as(u.uGal), expected, atol=4e-5, rtol=0
    )
    # Resolve the leap second more closely than the reference tolerance.
    np.testing.assert_allclose(
        np.diff(result.quantity.magnitude[1:4]),
        np.diff(expected[1:4]),
        atol=1e-6,
        rtol=0,
    )
    np.testing.assert_array_equal((epochs.jd1, epochs.jd2), parts)
    meta = result.metadata
    assert meta["admittance"] == mode
    assert meta["line_count"] == count
    assert meta["potential_catalogue"] == "HW1995"
    assert len(meta["inputs_sha256"]["hw1995_tab.txt"]) == 64
    assert meta["constituents"] == STATION.constituents
    json.dumps(meta, allow_nan=False)


def _subset(indices):
    return replace(
        STATION,
        constituents=STATION.constituents[indices],
        coefficients_uGal=STATION.coefficients_uGal[indices],
    )


def test_short_expansion_preserves_explicit_long_periods():
    epochs = Epoch.from_iso(["2021-01-01", "2000-01-01", "2021-01-01"], scale="utc")
    major = _subset(slice(8))
    long_period = _subset(slice(8, None))

    short = ocean_loading(epochs, major, admittance="short")
    mixed = ocean_loading(epochs, STATION, admittance="short")
    supplied = ocean_loading(epochs, long_period)

    assert short.metadata["line_count"] == 263
    assert short.metadata["nodal"] == "explicit satellites"
    np.testing.assert_allclose(
        mixed.quantity.magnitude,
        short.quantity.magnitude + supplied.quantity.magnitude,
        atol=1e-13,
    )
    np.testing.assert_array_equal(
        ocean_loading(epochs, STATION, admittance="off").quantity.m_as(u.uGal),
        ocean_loading(epochs, STATION).quantity.m_as(u.uGal),
    )


def test_full_expansion_retains_knots_and_uses_signed_long_period_response():
    # At frequencies below Mm its complex admittance is held constant.
    # HW95 gives opposite signs for the Ssa and lunar node potential heights.
    codes, coefficients, _ = _expand(STATION, "full")
    lines = dict(zip(map(tuple, codes), coefficients, strict=True))
    mm = STATION.coefficients_uGal[8]

    assert len(lines) == 342
    np.testing.assert_array_equal(np.bincount(codes[:, 0]), [79, 154, 109])
    assert (0, 0, 0, 0, 0, 0) not in lines
    assert lines[1, -1, 0, 0, 0, 0] == -1j * STATION.coefficients_uGal[1]
    assert lines[1, 1, 0, 0, 0, 0] == 1j * STATION.coefficients_uGal[3]
    assert lines[2, 0, 0, 0, 0, 0] == STATION.coefficients_uGal[5]
    assert lines[0, 1, 0, -1, 0, 0] == mm
    assert lines[0, 0, 2, 0, 0, 0] == pytest.approx(mm * 0.03098819534 / 0.03518398386)
    assert lines[0, 0, 0, 0, 1, 0] == pytest.approx(-mm * 0.02792878870 / 0.03518398386)


def test_missing_and_zero_ssa_remain_distinct_through_blq(tmp_path):
    explicit = replace(
        STATION,
        constituents=(*STATION.constituents, "SSA"),
        coefficients_uGal=(*STATION.coefficients_uGal, 0j),
    )
    epoch = Epoch.from_iso("2020-06-01", scale="utc")
    results = []
    for station in (STATION, explicit):
        path = tmp_path / f"{len(station.constituents)}.blq"
        write_blq(path, BLQTable.from_gravity(station))
        restored = read_blq(path).gravity_harmonics()

        result = ocean_loading(epoch, restored, admittance="full")
        expected = ocean_loading(epoch, station, admittance="full")

        assert result.quantity.ndim == 0
        assert result.quantity.magnitude == pytest.approx(
            expected.quantity.magnitude, abs=1e-12
        )
        assert result.metadata["constituents"] == restored.constituents
        results.append(result.quantity.magnitude)

    assert abs(results[0] - results[1]) > 0.01


def test_admittance_order_blocks_and_single_long_period():
    # A single supplied long period gives a constant admittance in its band.
    station = _subset(slice(9))
    reversed_station = replace(
        station,
        constituents=station.constituents[::-1],
        coefficients_uGal=station.coefficients_uGal[::-1],
    )
    epochs = Epoch.from_iso(["2020-06-01", "2000-01-01", "2016-12-31"], scale="utc")
    order = np.arange(2051) % 3

    expected = ocean_loading(epochs, station, admittance="full")
    actual = ocean_loading(epochs[order], reversed_station, admittance="full")

    np.testing.assert_allclose(
        actual.quantity.magnitude,
        expected.quantity.magnitude[order],
        atol=1e-13,
        rtol=0,
    )


def test_admittance_spline_reproduces_quadratics_and_holds_endpoints(monkeypatch):
    knots = np.array([0.9, 0.93, 0.997, 1.003])
    targets = np.array([0.8, 0.913, 0.98, 1.001, 1.1])
    clipped = np.clip(targets, knots[0], knots[-1])

    # Synthetic HW95 spectrum with four diurnal anchors and five
    # inferred lines. Undo the inferred diurnal quarter turn below.
    codes = np.array([[1, k, 0, 0, 0, 0] for k in range(9)])
    codes[:4] = [
        [1, -2, 0, 1, 0, 0],
        [1, -1, 0, 0, 0, 0],
        [1, 1, -2, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
    ]
    # Short mode requires the four semidiurnal anchors as well.
    codes = np.vstack(
        (
            codes,
            [
                [2, -1, 0, 1, 0, 0],
                [2, 0, 0, 0, 0, 0],
                [2, 2, -2, 0, 0, 0],
                [2, 2, 0, 0, 0, 0],
            ],
        )
    )
    monkeypatch.setattr(
        "gmeterpy.models.ocean_loading._admittance._catalogue",
        lambda raw: (codes, np.ones(13), np.r_[knots, targets, 2 * knots], "synthetic"),
    )
    station = replace(
        _subset(slice(8)), coefficients_uGal=tuple(knots**2 + 2j * knots) + (0j,) * 4
    )
    _, expanded, _ = _expand(station, "short")
    result = expanded[4:9] / 1j

    np.testing.assert_allclose(result, clipped**2 + 2j * clipped, atol=1e-14, rtol=0)


@pytest.mark.parametrize(
    ("mode", "station", "message"),
    [
        ("other", STATION, "admittance"),
        ("short", _subset(slice(1, None)), "Q1"),
        ("full", _subset(slice(8)), "MM, MF or SSA"),
    ],
)
def test_invalid_expansion(mode, station, message):
    with pytest.raises(ValueError, match=message):
        ocean_loading(
            Epoch.from_iso("2020-06-01", scale="utc"), station, admittance=mode
        )


def test_register_as_one_correction_in_observation_units():
    times = pd.date_range("2020-06-01", periods=3, freq="6h")
    data = pd.DataFrame({"g": 20.0, "c_tide": -1.0}, index=times)
    unit = u.nm / u.s**2
    rows = Readings(data, units={"g": unit, "c_tide": unit})
    expected = ocean_loading(rows.time, STATION).quantity.m_as(unit)

    rows.set_correction("c_ocean", ocean_loading, time="time", harmonics=STATION)
    rows.refresh_corrections("c_ocean")

    np.testing.assert_allclose(rows.data.g_result, 19 + expected)
    assert rows.metadata("c_ocean")["point"] == "A"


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
    with pytest.raises(ValueError):
        Epoch.from_mjd(np.ma.array([59000], mask=[True]), scale="utc")
    for epochs in (
        Epoch.from_mjd([], scale="utc"),
        Epoch.from_mjd([[59000]], scale="utc"),
        Epoch.from_iso("2020-01-01", scale="tt"),
        [59000],
    ):
        with pytest.raises(ValueError, match="UTC"):
            ocean_loading(epochs, STATION)

    with pytest.raises(TypeError, match="OceanLoadingHarmonics"):
        ocean_loading(Epoch.from_iso("2020-01-01", scale="utc"), {"M2": 1})


@pytest.mark.parametrize(
    "mode,count,packages",
    [
        ("off", 10, ("thegeodesy",)),
        ("auto", 1, ("thegeodesy",)),
        ("short", 8, ("pyTMD", "thegeodesy")),
        ("short", 10, ("pyTMD", "thegeodesy")),
        ("auto", 10, ("pyTMD", "thegeodesy")),
        ("full", 10, ("pyTMD", "thegeodesy")),
    ],
)
def test_prediction_provenance(mode, count, packages, monkeypatch):
    station = replace(
        STATION,
        constituents=STATION.constituents[:count],
        coefficients_uGal=STATION.coefficients_uGal[:count],
    )
    epoch = Epoch.from_iso("2016-12-31T23:59:60", scale="utc")
    # The wider gauge spectrum still uses pyTMD's FES arguments.
    # Supplied station waves must no longer take that path.
    monkeypatch.setattr(
        "pyTMD.constituents.arguments",
        lambda *a, **kw: pytest.fail("unexpected pyTMD FES prediction"),
    )
    monkeypatch.setattr(
        "pyTMD.astro.mean_longitudes",
        lambda *a, **kw: pytest.fail("unexpected pyTMD ephemeris"),
    )
    result = ocean_loading(epoch, station, admittance=mode)
    assert result.metadata["prediction"] == ", ".join(
        f"{name} {version(name)}" for name in packages
    )
