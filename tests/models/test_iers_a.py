"""Offline rapid and predicted Earth orientation for tides and pole coordinates."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from astropy import units as astro_units
from astropy.time import Time
from astropy.utils import iers
from thegeodesy import u

from gmeterpy.models._earth_orientation import final_earth_orientation
from gmeterpy.models.ocean_loading import OceanLoadingHarmonics, ocean_loading
from gmeterpy.models.polar_motion import get_polar_motion
from gmeterpy.models.tides import _pygtide, solid_earth_tide


def _tide(time, longitude=12, **kwargs):
    return solid_earth_tide(time, 45 * u.deg, longitude * u.deg, 100 * u.m, **kwargs)


def _ocean(time, **kwargs):
    station = OceanLoadingHarmonics(
        point="A",
        latitude_deg=45,
        longitude_deg=12,
        height_above_sea_m=100,
        model="Synthetic",
        method="Example",
        mass_policy="native",
        constituents=("S2",),
        coefficients_uGal=(1j,),
    )
    return ocean_loading(time, station, **kwargs)


@pytest.fixture
def bulletin(tmp_path, monkeypatch):
    # B ends on MJD 59000. Its last row overlaps a deliberately different A
    # row. UT1 becomes predictive one day earlier than the pole coordinates.
    final = iers.IERS_B(
        {
            "MJD": np.arange(58996, 59001) * astro_units.day,
            "PM_x": np.full(5, 0.12) * astro_units.arcsec,
            "PM_y": np.full(5, 0.32) * astro_units.arcsec,
            "UT1_UTC": np.full(5, -0.25) * astro_units.s,
        }
    )
    extension = iers.IERS_A(
        {
            "MJD": np.arange(59000, 59007) * astro_units.day,
            "PM_x_A": [0.9, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24] * astro_units.arcsec,
            "PM_y_A": [0.9, 0.30, 0.28, 0.26, 0.24, 0.22, 0.20] * astro_units.arcsec,
            "UT1_UTC_A": [0.5, -0.251, -0.252, -0.253, -0.254, -0.255, -0.256]
            * astro_units.s,
            "PolPMFlag_A": list("IIIIPPP"),
            "UT1Flag_A": list("IIIPPPP"),
        }
    )

    for name in ("IERS_B_FILE", "IERS_A_FILE"):
        path = tmp_path / name
        path.write_text(name)
        monkeypatch.setattr(iers, name, str(path))

    monkeypatch.setattr(iers.IERS_B, "read", lambda _: final)
    monkeypatch.setattr(iers.IERS_A, "read", lambda _: extension)
    return extension


@pytest.mark.parametrize("model", [get_polar_motion, _tide, _ocean])
def test_final_is_offline_and_preferred(monkeypatch, tmp_path, model):
    # Even a permissive request for historical observations needs only B.
    monkeypatch.setattr(iers, "IERS_A_FILE", str(tmp_path / "absent"))
    epoch = Time("2020-06-01")
    end = Time(final_earth_orientation().days[-1])
    reference = model(epoch)

    for choice in ("rapid", "predicted"):
        result = model(epoch, earth_orientation=choice)
        if model is get_polar_motion:
            for actual, expected in zip(result, reference, strict=True):
                assert actual.quantity == expected.quantity
        else:
            assert result.quantity == reference.quantity
        value = result[0] if model is get_polar_motion else result
        assert value.metadata["earth_orientation"]["status"] == "final"
        assert "iers_a" not in value.metadata["inputs_sha256"]

    with pytest.raises(ValueError, match="final IERS B"):
        model(end)
    with pytest.raises(ValueError, match="earth_orientation"):
        model(epoch, earth_orientation="auto")


def test_mixed_pole_intervals(bulletin):
    epochs = Time([[59003.5, 58999.5], [59000.5, 59003.5]], format="mjd")

    x, y, status = get_polar_motion(epochs, True, earth_orientation="predicted")

    assert status == ["IERS_A_PREDICTION", "IERS_B", "IERS_A", "IERS_A_PREDICTION"]
    np.testing.assert_allclose(x.quantity.magnitude, [[0.19, 0.12], [0.13, 0.19]])
    np.testing.assert_allclose(y.quantity.magnitude, [[0.25, 0.32], [0.31, 0.25]])
    assert x.metadata == y.metadata
    assert x.metadata["earth_orientation"]["status"] == "predicted"
    assert (
        x.metadata["inputs_sha256"]["iers_a"]
        == sha256(Path(iers.IERS_A_FILE).read_bytes()).hexdigest()
    )

    transition = Time(59003, format="mjd")
    before = get_polar_motion(
        transition - 1 * astro_units.ns, True, earth_orientation="rapid"
    )
    assert before[2] == ["IERS_A"]
    with pytest.raises(ValueError, match="rapid"):
        get_polar_motion(transition, earth_orientation="rapid")


def test_independent_ut1_and_pole_flags(bulletin):
    epoch = Time(59002, format="mjd")

    x, _, status = get_polar_motion(epoch, True, earth_orientation="predicted")

    assert status == ["IERS_A"]
    assert x.metadata["earth_orientation"]["status"] == "rapid"

    with pytest.raises(ValueError, match="rapid"):
        _tide(epoch, earth_orientation="rapid")
    with pytest.raises(ValueError, match="rapid"):
        _ocean(epoch, earth_orientation="rapid")


def test_ocean_uses_bracketing_ut1_values_across_bulletins(bulletin):
    # The first B day is sufficient for the ocean model. The B/A boundary
    # retains the B value at the shared midnight despite a different A row.
    times = Time([59002.5, 58996.0, 59000.5], format="mjd")
    offsets = np.array([-0.2525, -0.25, -0.2505])
    expected = np.sin(4 * np.pi * (times.mjd % 1 + offsets / 86400))

    result = _ocean(times, earth_orientation="predicted")
    rapid = _ocean(times[2], earth_orientation="rapid")

    np.testing.assert_allclose(result.quantity.magnitude, expected, atol=1e-10, rtol=0)
    assert result.metadata["earth_orientation"]["status"] == "predicted"
    assert rapid.metadata["earth_orientation"]["status"] == "rapid"
    assert result.quantity[2] == rapid.quantity
    assert set(result.metadata["inputs_sha256"]) == {"iers_b", "iers_a"}
    with pytest.raises(ValueError, match="final IERS B"):
        _ocean(times[2])
    with pytest.raises(ValueError, match="final IERS B"):
        _tide(times[1])


def test_full_spectrum_uses_selected_ut1_and_independent_tt(bulletin):
    from pyTMD.astro import mean_longitudes

    from gmeterpy.models.ocean_loading._admittance import _expand

    station = OceanLoadingHarmonics(
        point="A",
        latitude_deg=45,
        longitude_deg=12,
        height_above_sea_m=100,
        model="Synthetic",
        method="Example",
        mass_policy="native",
        constituents=("M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1", "MF", "MM"),
        coefficients_uGal=tuple(complex(k, -0.5) for k in range(10)),
    )
    times = Time([59002.5, 58999.5, 59000.5], format="mjd")
    # UT1 on a forecast interval, a final interval and the B/A boundary.
    times.delta_ut1_utc = [-0.2525, -0.25, -0.2505]
    s, h, p, node, peri = mean_longitudes(times.tt.mjd, method="ASTRO5")
    tau = 360 * (times.ut1.mjd % 1) - s + h
    angles = np.column_stack((tau, s, h, p, -node, peri))
    codes, coefficients, _ = _expand(station, "full")
    expected = -(np.exp(1j * np.deg2rad(angles @ codes.T)) @ coefficients).real

    times.delta_ut1_utc = 0.8
    result = ocean_loading(
        times, station, earth_orientation="predicted", admittance="full"
    )

    np.testing.assert_allclose(result.quantity.magnitude, expected, atol=2e-9, rtol=0)
    assert result.metadata["earth_orientation"]["status"] == "predicted"
    assert set(result.metadata["inputs_sha256"]) == {
        "iers_b",
        "iers_a",
        "hw1995_tab.txt",
    }
    with pytest.raises(ValueError, match="rapid"):
        ocean_loading(times, station, earth_orientation="rapid", admittance="full")


def test_rapid_ut1_stops_before_forecasts(bulletin):
    epoch = Time(59001.5, format="mjd")

    rapid = _tide(epoch, earth_orientation="rapid")
    permissive = _tide(epoch, earth_orientation="predicted")

    assert rapid.quantity == permissive.quantity
    assert rapid.metadata["earth_orientation"]["status"] == "rapid"
    assert permissive.metadata["earth_orientation"]["status"] == "rapid"
    assert _pygtide._worker.table.mjd[-1] == 59002
    assert _pygtide._worker.table.ut1_utc[-1] == bulletin["UT1_UTC_A"][2].value


def test_mixed_tide_blocks(bulletin):
    times = Time([59004.25, 58997.25, 59000.5], format="mjd")

    tide = _tide(times, earth_orientation="predicted")
    meta = tide.metadata

    assert [block["earth_orientation_status"] for block in meta["blocks"]] == [
        "final",
        "rapid",
        "predicted",
    ]
    assert meta["earth_orientation"]["status"] == "predicted"
    assert (
        meta["inputs_sha256"]["iers_a"]
        == sha256(Path(iers.IERS_A_FILE).read_bytes()).hexdigest()
    )
    assert not meta["pole"] and not meta["lod"]
    json.dumps(meta, allow_nan=False)

    table = _pygtide._worker.table
    np.testing.assert_array_equal(table.ut1_utc[:5], np.full(5, -0.25))
    np.testing.assert_array_equal(table.ut1_utc[5:], bulletin["UT1_UTC_A"][1:].value)
    assert not table.ut1_utc.flags.writeable


def test_updated_predictions_reach_eterna(bulletin):
    hours = Time(59004 + np.arange(24) / 24, format="mjd")
    before = _tide(hours, earth_orientation="predicted")
    worker = _pygtide._worker

    # Advancing UT1 by a quarter second rotates the tidal argument by
    # the same angle as shifting station longitude east by 3.75 arcsec.
    shift = 0.25
    reference = _tide(hours, longitude=12 + shift / 240, earth_orientation="predicted")
    assert _pygtide._worker is worker

    bulletin["UT1_UTC_A"][4] += shift * astro_units.s
    Path(iers.IERS_A_FILE).write_text("revised prediction")
    after = _tide(hours, earth_orientation="predicted")

    assert _pygtide._worker is not worker
    for key in ("iers_a", "etpolut1.bin"):
        assert (
            before.metadata["inputs_sha256"][key]
            != after.metadata["inputs_sha256"][key]
        )
    assert np.max(np.abs(after.quantity.magnitude - before.quantity.magnitude)) > 1e-4
    np.testing.assert_allclose(
        after.quantity.magnitude, reference.quantity.magnitude, atol=2e-7, rtol=0
    )


@pytest.mark.parametrize("model", [get_polar_motion, _tide, _ocean])
def test_last_prediction_is_an_endpoint(bulletin, model):
    end = Time(59006, format="mjd")
    model(end - 1 * astro_units.s, earth_orientation="predicted")

    with pytest.raises(ValueError, match="predicted"):
        model(end, earth_orientation="predicted")


@pytest.mark.parametrize(
    ("column", "index", "value", "message"),
    [
        ("MJD", 1, 59002 * astro_units.day, "consecutive"),
        ("UT1_UTC_A", 3, np.nan * astro_units.s, "UT1_UTC_A"),
        ("PolPMFlag_A", 2, "?", "PolPMFlag_A"),
        ("PolPMFlag_A", 1, "P", "follow predictions"),
    ],
)
def test_invalid_extension(bulletin, column, index, value, message):
    bulletin[column][index] = value

    with pytest.raises(ValueError, match=message):
        get_polar_motion(Time(59004, format="mjd"), earth_orientation="predicted")


def test_installed_predictions(monkeypatch):
    def unexpected_download(*args, **kwargs):
        pytest.fail("The models must use the installed IERS files offline")

    monkeypatch.setattr(iers.IERS_Auto, "open", unexpected_download)
    source = iers.IERS_A.read(iers.IERS_A_FILE)
    # Choose a bracket late in the forecast without fixing the release date.
    time = Time(source["MJD"][-2].value + 0.25, format="mjd")
    expected = source.pm_xy(time)

    x, y, status = get_polar_motion(time, True, earth_orientation="predicted")
    tide = _tide(time, earth_orientation="predicted")

    assert status == ["IERS_A_PREDICTION"]
    for value, reference in zip((x, y), expected, strict=True):
        np.testing.assert_allclose(
            value.quantity.magnitude, reference.to_value(astro_units.arcsec), atol=1e-12
        )
    assert tide.metadata["earth_orientation"]["status"] == "predicted"
    assert np.isfinite(tide.quantity.magnitude)
    assert _pygtide._worker.table.ut1_utc[-1] == source["UT1_UTC_A"][-1].value
