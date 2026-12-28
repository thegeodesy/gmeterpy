"""Standalone predictions at synthetic stations, with the installed engine."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pygtide
import pytest
from thegeodesy import u
from thegeodesy.referencing import Epoch, Interval

from gmeterpy.models._iers import installed_orientation
from gmeterpy.models.tides import _etpred, _pygtide, solid_earth_tide

STATION = dict(latitude=45 * u.deg, longitude=12 * u.deg, height=100 * u.m)
EPOCHS = Epoch.from_iso(
    [
        "2020-06-01T00:00:00",
        "2020-06-01T06:00:00",
        "2020-06-01T17:23:15.250",
        "2020-06-02T00:02:00",
    ],
    scale="utc",
)


def test_station_uses_terrestrial_centuries(monkeypatch):
    # TT was 64.184 s ahead of UTC at J2000.0 and one Julian day later.
    epochs = Epoch.from_iso(
        ["2000-01-01T11:58:55.816", "2000-01-02T11:58:55.816"], scale="utc"
    )
    response = _pygtide.station_response
    received = []

    def capture(latitude, height, centuries):
        received.extend(centuries)
        return response(latitude, height, centuries)

    monkeypatch.setattr(_pygtide, "station_response", capture)
    solid_earth_tide(epochs, **STATION)

    np.testing.assert_allclose(
        received, [0, 1 / 36525], atol=1e-9 / (36525 * 86400), rtol=0
    )


def test_signed_correction_and_provenance():
    correction = solid_earth_tide(time=EPOCHS, **STATION)

    # PyGTide 0.9.7, 26 KSM03 groups, minus the downward signal in nm/s²
    # divided by ten, plus the direct permanent correction exactly once.
    assert correction.quantity.units == u.uGal
    np.testing.assert_allclose(
        correction.quantity.magnitude,
        [-76.64710036, 11.82068271, -24.81995085, -71.02434468],
        atol=2e-6,
        rtol=0,
    )

    meta = correction.metadata
    assert (meta["model"], meta["version"]) == ("pygtide", "0.9.7")
    assert (meta["potential"], meta["response"]) == ("KSM03", "DDW99")
    assert meta["tide_system"] == "zero-tide"
    assert not meta["pole"] and not meta["lod"]
    assert meta["ellipsoidal_height_m"] == 100
    table = installed_orientation(
        Epoch.from_iso("2020-06-01", scale="utc"), "final", component="ut1"
    )
    assert meta["earth_orientation"] == table.metadata
    assert meta["earth_orientation"]["status"] == "final"
    assert meta["inputs_sha256"]["iers_b"] == table.final.source_sha256

    assert set(meta["inputs_sha256"]) == {
        "ksm03.bin",
        "etddt.dat",
        "etpolut1.bin",
        "iers_b",
    }
    assert all(len(digest) == 64 for digest in meta["inputs_sha256"].values())

    (block,) = meta["blocks"]
    assert block["step_s"] == 60 and block["hours"] == 48

    groups = np.asarray(block["groups"])
    assert groups.shape == (26, 4)
    assert groups[0, 0] > 0
    assert np.all(groups[1:, 0] > groups[:-1, 1])
    assert np.all(groups[:, 3] == 0)

    json.dumps(meta, allow_nan=False)


@pytest.mark.parametrize(
    "lat, lon, height, reference",
    [
        (45, 12, 100, [-76.638781, 11.796539, -24.821798, -71.015799]),
        (-35, 140, 320, [44.791104, -80.724731, -50.441076, 42.339759]),
        (0, -15, 0, [60.171232, 7.551009, -42.854854, 107.089528]),
        (90, 0, 20, [-79.287738, -79.796511, -79.878457, -79.378565]),
        (-90, 0, 20, [-78.818152, -79.592987, -80.193893, -79.997656]),
    ],
)
def test_ephemeris_comparison(lat, lon, height, reference):
    # Independent synthesis at the observation epochs using JPL DE440s,
    # degree 2-5 forcing and DDW99 frequency response, in zero-tide µGal.
    # The tolerance bounds the differences at these synthetic stations.
    result = solid_earth_tide(EPOCHS, lat * u.deg, lon * u.deg, height * u.m)

    np.testing.assert_allclose(result.quantity.magnitude, reference, rtol=0, atol=0.03)


def test_scalar_and_equivalent_units():
    value = solid_earth_tide(
        EPOCHS[0], np.pi / 4 * u.rad, 720 * u.arcmin, 0.1 * u.km, model="pygtide"
    )

    assert value.quantity.ndim == 0
    assert value.quantity.m_as(u.uGal) == pytest.approx(-76.64710036, abs=2e-6)
    assert value.metadata["blocks"][0]["step_s"] == 3600


def test_masked_time_rejected_before_prediction():
    with pytest.raises(ValueError):
        Epoch.from_mjd(np.ma.array([58000], mask=[True]), scale="utc")


def test_time_order_interpolation_and_gaps():
    epochs = Epoch.from_iso(
        [
            "2020-06-01T17:24:00",
            "2000-01-01T06:00:00",
            "2020-06-01T17:23:15.250",
            "2020-06-01T17:23:00",
            "2020-06-01T17:23:15.250",
        ],
        scale="utc",
    )

    result = solid_earth_tide(epochs, **STATION)
    values = result.quantity.magnitude

    assert values[2] == values[4]
    assert values[2] == pytest.approx(
        values[3] + (values[0] - values[3]) * 15.25 / 60, abs=1e-10
    )

    assert values[1] == pytest.approx(
        solid_earth_tide(epochs[1], **STATION).quantity.magnitude, abs=1e-8
    )
    assert [block["hours"] for block in result.metadata["blocks"]] == [6, 24]


def test_block_limit():
    days = np.datetime64("2019-12-31") + np.arange(367)

    assert [len(block) for block in _pygtide._blocks(days)] == [366, 1]


def test_leap_boundary_and_offline_scope(monkeypatch):
    epochs = Epoch.from_iso(
        ["2016-12-31T23:59:59", "2017-01-01T00:00:00", "2017-01-01T00:00:01"],
        scale="utc",
    )

    monkeypatch.setattr(
        "socket.create_connection", lambda *a, **kw: pytest.fail("network lookup")
    )
    values = solid_earth_tide(epochs, **STATION)

    np.testing.assert_allclose(
        values.quantity.magnitude,
        [110.45228396, 110.45575385, 110.45908436],
        rtol=0,
        atol=2e-6,
    )


def test_stale_time_file_at_interpolation_endpoint():
    # Simulate an engine file missing the new TT offset on 1 January 2017.
    table = installed_orientation(
        Epoch.from_iso("2020-06-01", scale="utc"), "final", component="ut1"
    )
    worker = _pygtide._get_worker(table)
    (worker.directory / "etddt.dat").write_text("2015.49589 2457204.50000 68.184\n")

    with pytest.raises(ValueError, match="TT minus UTC"):
        solid_earth_tide(
            Epoch.from_iso("2016-12-31T23:59:59.5", scale="utc"), **STATION
        )

    assert not worker.directory.exists()


def test_final_grid_endpoint():
    table = installed_orientation(
        Epoch.from_iso("2020-06-01", scale="utc"), "final", component="ut1"
    )
    last = Epoch.from_datetime64(table.days[-1], scale="utc")

    result = solid_earth_tide(last + Interval(-1), **STATION)

    assert np.isfinite(result.quantity.magnitude)
    assert result.metadata["blocks"][0]["hours"] == 24
    with pytest.raises(ValueError, match="IERS B"):
        solid_earth_tide(last, **STATION)


@pytest.fixture
def engine_grid(monkeypatch):
    # Exercise ETERNA error handling directly. Patches in the test process
    # must not affect the separate interpreter serving solid_earth_tide.
    monkeypatch.setattr(_etpred, "_engine", lambda: pygtide.pygtide(msg=False))
    return (
        (45, 12, 100),
        np.deg2rad(44.8),
        pd.Timestamp("2016-06-01", tz="UTC"),
        1,
        3600,
    )


def test_incomplete_wave_coverage(monkeypatch, engine_grid):
    original = _etpred._wave_groups

    def omit_first_group(latitude):
        groups, intervals = original(latitude)
        return groups[1:], intervals

    monkeypatch.setattr(_etpred, "_wave_groups", omit_first_group)

    with pytest.raises(RuntimeError, match="wave groups"):
        _etpred._periodic(*engine_grid)


@pytest.mark.parametrize("corrupt", ["time", "signal"])
def test_invalid_engine_output(monkeypatch, engine_grid, corrupt):
    engine = pygtide.pygtide
    original = engine.results

    def invalid_results(self):
        frame = original(self)
        if corrupt == "time":
            return frame.iloc[::-1]

        frame["Signal [nm/s**2]"] = np.nan
        return frame

    monkeypatch.setattr(engine, "results", invalid_results)

    with pytest.raises(RuntimeError, match=r"time grid|Incomplete solid Earth"):
        _etpred._periodic(*engine_grid)


def test_parallel_stations():
    def predict(latitude):
        return solid_earth_tide(
            EPOCHS, latitude * u.deg, 12 * u.deg, 100 * u.m
        ).quantity.magnitude

    latitudes = [10, 45, -60, 10]
    expected = [predict(lat) for lat in latitudes]

    with ThreadPoolExecutor(max_workers=3) as pool:
        actual = list(pool.map(predict, latitudes))

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "time, message",
    [
        ("2020-06-01", "UTC"),
        (EPOCHS.to_scale("tt"), "UTC"),
        (Epoch.from_mjd([], scale="utc"), "nonempty"),
        (EPOCHS[[[0, 1], [2, 3]]], "scalar"),
        (Epoch.from_iso("2016-12-31T23:59:60.5", scale="utc"), "leap second"),
        (Epoch.from_iso("1971-12-31", scale="utc"), "1972"),
        (Epoch.from_mjd(90000, scale="utc"), "IERS B"),
    ],
)
def test_invalid_time(time, message):
    with pytest.raises(ValueError, match=message):
        solid_earth_tide(time, **STATION)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"latitude": 45}, TypeError),
        ({"latitude": 45 * u.m}, ValueError),
        ({"latitude": [45] * u.deg}, ValueError),
        ({"latitude": u.Quantity(np.ma.array(45, mask=True), u.deg)}, ValueError),
        ({"latitude": -91 * u.deg}, ValueError),
        ({"longitude": 181 * u.deg}, ValueError),
        ({"height": np.nan * u.m}, ValueError),
        ({"height": 5001 * u.m}, ValueError),
        ({"model": "unknown"}, ValueError),
    ],
)
def test_invalid_station_or_model(kwargs, error):
    with pytest.raises(error):
        solid_earth_tide(EPOCHS, **(STATION | kwargs))


@pytest.mark.parametrize("latitude", [35.445, 35.447, -35.445, -35.447])
def test_unstable_zonal_factor(latitude):
    with pytest.raises(ValueError, match="harmonic node"):
        solid_earth_tide(EPOCHS, latitude * u.deg, 12 * u.deg, 0 * u.m)
