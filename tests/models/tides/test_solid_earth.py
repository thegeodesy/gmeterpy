"""Standalone predictions at synthetic stations, with the installed engine."""

import json
from concurrent.futures import ThreadPoolExecutor
from struct import pack

import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time
from astropy.utils import iers
from astropy.utils.masked import Masked

from gmeterpy.models.tides import _pygtide, solid_earth_tide

STATION = dict(latitude=45 * u.deg, longitude=12 * u.deg, height=100 * u.m)
EPOCHS = Time(
    [
        "2020-06-01T00:00:00",
        "2020-06-01T06:00:00",
        "2020-06-01T17:23:15.250",
        "2020-06-02T00:02:00",
    ],
    scale="utc",
)


def test_signed_correction_and_provenance():
    correction = solid_earth_tide(time=EPOCHS, **STATION)

    # PyGTide 0.9.7, 26 KSM03 groups, minus the downward signal in nm/s²
    # divided by ten, plus the direct permanent correction exactly once.
    assert correction.unit == u.uGal
    np.testing.assert_allclose(
        correction.value,
        [-76.64710036, 11.82068271, -24.81995085, -71.02434468],
        atol=2e-6,
        rtol=0,
    )

    meta = correction.info.meta
    assert (meta["model"], meta["version"]) == ("pygtide", "0.9.7")
    assert (meta["potential"], meta["response"]) == ("KSM03", "DDW99")
    assert meta["tide_system"] == "zero-tide"
    assert not meta["pole"] and not meta["lod"]
    assert meta["ellipsoidal_height_m"] == 100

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

    np.testing.assert_allclose(result.value, reference, rtol=0, atol=0.03)


def test_scalar_and_equivalent_units():
    value = solid_earth_tide(
        EPOCHS[0], np.pi / 4 * u.rad, 720 * u.arcmin, 0.1 * u.km, model="pygtide"
    )

    assert value.isscalar
    assert value.to_value(u.uGal) == pytest.approx(-76.64710036, abs=2e-6)
    assert value.info.meta["blocks"][0]["step_s"] == 3600


def test_time_order_interpolation_and_gaps():
    epochs = Time(
        [
            "2020-06-01T17:24:00",
            "2000-01-01T06:00:00",
            "2020-06-01T17:23:15.250",
            "2020-06-01T17:23:00",
            "2020-06-01T17:23:15.250",
        ]
    )

    result = solid_earth_tide(epochs, **STATION)
    values = result.value

    assert values[2] == values[4]
    assert values[2] == pytest.approx(
        values[3] + (values[0] - values[3]) * 15.25 / 60, abs=1e-10
    )

    assert values[1] == pytest.approx(
        solid_earth_tide(epochs[1], **STATION).value, abs=1e-8
    )
    assert [block["hours"] for block in result.info.meta["blocks"]] == [6, 24]


def test_block_limit():
    days = np.datetime64("2019-12-31") + np.arange(367)

    assert [len(block) for block in _pygtide._blocks(days)] == [366, 1]


def test_leap_boundary_and_offline_scope():
    epochs = Time(["2016-12-31T23:59:59", "2017-01-01T00:00:00", "2017-01-01T00:00:01"])

    with iers.conf.set_temp("auto_download", True):
        values = solid_earth_tide(epochs, **STATION)
        assert iers.conf.auto_download

    np.testing.assert_allclose(
        values.value,
        [110.45228396, 110.45575385, 110.45908436],
        rtol=0,
        atol=2e-6,
    )


def test_stale_time_file_at_interpolation_endpoint(tmp_path, monkeypatch):
    data = tmp_path / "commdat"
    data.mkdir()

    # A header and four midnight records spanning the 2016 leap second.
    (data / "etpolut1.bin").write_bytes(pack("=ii", 57752, 5).ljust(5 * 32, b"\0"))
    (data / "etddt.dat").write_text("2015.49589 2457204.50000 68.184\n")
    monkeypatch.setattr(_pygtide.pygtide, "__file__", str(tmp_path / "__init__.py"))

    with pytest.raises(ValueError, match="TT minus UTC"):
        solid_earth_tide(Time("2016-12-31T23:59:59.5"), **STATION)


def test_ut1_coverage(monkeypatch):
    # The installed IERS B table extends beyond this simulated PyGTide file.
    monkeypatch.setattr(
        _pygtide,
        "_ut1_range",
        lambda _: (np.datetime64("1962-01-01"), np.datetime64("2020-06-02")),
    )

    assert np.isfinite(solid_earth_tide(EPOCHS[2], **STATION).value)

    with pytest.raises(ValueError, match=r"UT1 coverage.*2020-06-02"):
        solid_earth_tide(EPOCHS, **STATION)


def test_incomplete_wave_coverage(monkeypatch):
    original = _pygtide._wave_groups

    def omit_first_group(latitude):
        groups, intervals = original(latitude)
        return groups[1:], intervals

    monkeypatch.setattr(_pygtide, "_wave_groups", omit_first_group)

    with pytest.raises(RuntimeError, match="wave groups"):
        solid_earth_tide(EPOCHS[0], **STATION)


@pytest.mark.parametrize("corrupt", ["time", "signal"])
def test_invalid_engine_output(monkeypatch, corrupt):
    engine = _pygtide.pygtide.pygtide
    original = engine.results

    def invalid_results(self):
        frame = original(self)
        if corrupt == "time":
            return frame.iloc[::-1]

        frame["Signal [nm/s**2]"] = np.nan
        return frame

    monkeypatch.setattr(engine, "results", invalid_results)

    with pytest.raises(RuntimeError, match=r"time grid|Incomplete solid Earth"):
        solid_earth_tide(EPOCHS[0], **STATION)


def test_parallel_stations():
    def predict(latitude):
        return solid_earth_tide(EPOCHS, latitude * u.deg, 12 * u.deg, 100 * u.m).value

    latitudes = [10, 45, -60, 10]
    expected = [predict(lat) for lat in latitudes]

    with ThreadPoolExecutor(max_workers=3) as pool:
        actual = list(pool.map(predict, latitudes))

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "time, message",
    [
        ("2020-06-01", "UTC"),
        (EPOCHS.tt, "UTC"),
        (Time([], format="mjd"), "nonempty"),
        (EPOCHS.reshape(2, 2), "scalar"),
        (Time(np.ma.array([58000], mask=[True]), format="mjd"), "unmasked"),
        (Time("2016-12-31T23:59:60.5"), "leap second"),
        (Time("1971-12-31"), "1972"),
        (Time(90000, format="mjd"), "IERS B"),
    ],
)
def test_invalid_time(time, message):
    with pytest.raises(ValueError, match=message):
        solid_earth_tide(time, **STATION)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"latitude": 45}, TypeError),
        ({"latitude": 45 * u.m}, u.UnitsError),
        ({"latitude": [45] * u.deg}, ValueError),
        ({"latitude": Masked(45 * u.deg, mask=True)}, ValueError),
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
