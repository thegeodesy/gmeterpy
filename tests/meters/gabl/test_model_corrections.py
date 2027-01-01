"""GABL corrections at the UTC epochs of individual drops."""

from dataclasses import replace

import astropy_iers_data as iers
import numpy as np
import pandas as pd
import pytest
from thegeodesy import u
from thegeodesy.data import read_iers_a
from thegeodesy.referencing import Epoch

from gmeterpy.meters.gabl import GABLProject, corrections
from gmeterpy.models import Measurement
from gmeterpy.models.ocean_loading import OceanLoadingHarmonics, ocean_loading
from gmeterpy.models.polar_motion import get_polar_motion, polar_motion_correction
from gmeterpy.models.tides import solid_earth_tide

STATION = dict(
    time="time", latitude="lat", longitude="lon", ellipsoidal_height=280 * u.m
)
OCEAN = dict(
    time="time",
    latitude="lat",
    longitude="lon",
    elevation="height",
    harmonics=OceanLoadingHarmonics(
        point="A",
        latitude_deg=48,
        longitude_deg=15,
        height_above_sea_m=249.7,
        recorded_elevation_m=250,
        model="Synthetic",
        method="Example",
        mass_policy="native",
        constituents=("M2",),
        coefficients_uGal=(1 - 0.5j,),
    ),
)


@pytest.fixture
def project():
    epochs = pd.to_datetime(
        [
            "2020-06-02 00:00:00.125",
            "2020-06-01 23:59:59.875",
            "2020-06-02 00:00:00.125",
        ],
        utc=True,
    ).tz_convert("Europe/Vienna")
    data = pd.DataFrame(
        {
            "g": [981000003.0, 981000001.0, 981000002.0],
            "lat": 48.0,
            "lon": 15.0,
            "height": 250.0,
            "xp": 0.1,
            "yp": 0.2,
            "c_tide": 100.0,
            "c_ocean": [-2.0, 0.0, 2.0],
            "c_polar": 3.0,
        },
        index=epochs,
    )
    return GABLProject(data=data)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("lat", np.nan * u.deg, "latitude"),
        ("lon", np.inf * u.deg, "longitude"),
        ("height", [250, 251, 250] * u.m, "elevation"),
    ],
)
def test_station_edits_are_checked_without_a_model(project, key, value, message):
    before = project.data.copy()

    with pytest.raises(ValueError, match=message):
        project.add_quantity_column(key, value)

    pd.testing.assert_frame_equal(project.data, before)


def test_station_ids_must_agree_in_an_existing_drop_table(project):
    rows = project.data.assign(sid=["0001", "0001", "0002"])

    with pytest.raises(ValueError, match="station identifier"):
        GABLProject(data=rows)


def test_tide_matches_model_at_utc_epochs_and_keeps_other_terms(project):
    original = project.data.copy()
    utc = Epoch.from_iso(
        [
            "2020-06-02T00:00:00.125",
            "2020-06-01T23:59:59.875",
            "2020-06-02T00:00:00.125",
        ],
        scale="utc",
    )
    expected = solid_earth_tide(utc, 48 * u.deg, 15 * u.deg, 280 * u.m)

    project.set_correction("c_tide", corrections.solid_earth_tide, **STATION)

    retained = ["g", "height", "c_ocean", "c_polar", "xp", "yp"]
    pd.testing.assert_frame_equal(project.data[retained], original[retained])
    np.testing.assert_allclose(
        project.data.c_tide, expected.quantity.magnitude, atol=1e-10, rtol=0
    )
    np.testing.assert_array_equal(
        project.data.g_result,
        original.g + expected.quantity.magnitude + original.c_ocean + original.c_polar,
    )
    assert project.metadata("c_tide") == expected.metadata


def test_station_loading_replaces_only_the_ocean_term_and_follows_drops(project):
    before = project.data.copy()
    expected = ocean_loading(project.time, OCEAN["harmonics"], admittance="auto")

    project.set_correction("c_ocean", corrections.ocean_loading, **OCEAN)

    np.testing.assert_array_equal(project.data.c_ocean, expected.quantity.magnitude)
    assert project.metadata("c_ocean") == expected.metadata
    np.testing.assert_array_equal(
        project.data.g_result,
        before.g + before.c_tide + expected.quantity.magnitude + before.c_polar,
    )
    retained = ["g", "c_tide", "c_polar", "height", "xp", "yp"]
    pd.testing.assert_frame_equal(project.data[retained], before[retained])

    project.data = project.data.iloc[[1, 2, 0]].copy()
    project.refresh_corrections("c_ocean")
    np.testing.assert_array_equal(
        project.data.c_ocean, expected.quantity.magnitude[[1, 2, 0]]
    )


@pytest.mark.parametrize(
    ("waves", "mode", "inferred"),
    [
        ("M2 S2 N2 K2 K1 O1 P1 MM MF SSA", "off", False),
        ("M2 S2 N2 K2 K1 O1 P1 Q1", "short", False),
        ("M2 S2 N2 K2 K1 O1 P1 Q1 MM", "full", True),
        ("M2 S2 N2 K2 K1 O1 P1 Q1 MF", "full", True),
        ("M2 S2 N2 K2 K1 O1 P1 Q1 SSA", "full", False),
    ],
)
def test_gabl_default_follows_available_waves(project, waves, mode, inferred):
    # The final wave is supplied with zero amplitude. It constrains the
    # interpolation just like any nonzero coefficient.
    names = tuple(waves.split())
    site = replace(
        OCEAN["harmonics"],
        constituents=names,
        coefficients_uGal=(0.1j,) * (len(names) - 1) + (0j,),
    )
    inputs = {**OCEAN, "harmonics": site}
    expected = ocean_loading(project.time, site, admittance=mode)

    project.set_correction("c_ocean", corrections.ocean_loading, **inputs)

    result = project.measurement("c_ocean")
    assert result.metadata["requested_admittance"] == "auto"
    assert result.metadata["admittance"] == mode
    assert result.metadata["ssa_inferred"] == inferred
    np.testing.assert_array_equal(
        result.quantity.m_as(u.uGal), expected.quantity.m_as(u.uGal)
    )

    project.set_correction(
        "c_ocean", corrections.ocean_loading, **inputs, admittance="off"
    )
    np.testing.assert_array_equal(
        project.quantity("c_ocean").m_as(u.uGal),
        ocean_loading(project.time, site).quantity.m_as(u.uGal),
    )


@pytest.mark.parametrize(
    ("column", "changed"),
    [("lat", 49 * u.deg), ("lon", 16 * u.deg), ("height", [250, 250, 251] * u.m)],
)
def test_station_changes_invalidate_harmonics_atomically(project, column, changed):
    project.set_correction("c_ocean", corrections.ocean_loading, **OCEAN)
    before = project.data.copy()

    with pytest.raises(ValueError, match="ocean loading solution"):
        project.add_quantity_column(column, changed)

    pd.testing.assert_frame_equal(project.data, before)
    assert project.metadata("c_ocean")["point"] == "A"


def test_loading_registration_cannot_bypass_site_checks(project):
    before = project.data.copy()

    with pytest.raises(ValueError, match="c_ocean"):
        project.set_correction("c_tide", corrections.ocean_loading, **OCEAN)
    with pytest.raises(ValueError, match=r"corrections\.ocean_loading"):
        project.set_correction(
            "c_ocean", ocean_loading, time="time", harmonics=OCEAN["harmonics"]
        )
    for key, literal in [("latitude", 48 * u.deg), ("time", project.time)]:
        with pytest.raises(ValueError, match="Bind"):
            project.set_correction(
                "c_ocean", corrections.ocean_loading, **{**OCEAN, key: literal}
            )
    pd.testing.assert_frame_equal(project.data, before)

    project.data["station"] = ["A", "A", "B"]
    with pytest.raises(ValueError, match="one GABL station"):
        project.set_correction("c_ocean", corrections.ocean_loading, **OCEAN)
    assert project.corrections["c_ocean"] == ("c_ocean", {})


def test_precomputed_loading_cannot_be_added_twice(project):
    prediction = ocean_loading(project.time, OCEAN["harmonics"])
    scalar = ocean_loading(project.time[0], OCEAN["harmonics"])
    project.set_correction("c_ocean", corrections.ocean_loading, **OCEAN)
    project.add_quantity_column("preview", prediction)
    before = project.data.copy()

    for source in (
        prediction,
        scalar,
        "preview",
        project.data.preview.copy(),
        lambda: project.data.preview,
        lambda: project.data.c_ocean,
        lambda: prediction,
    ):
        with pytest.raises(ValueError, match="c_ocean"):
            project.set_correction("c_extra", source)

    with pytest.raises(ValueError, match="c_ocean"):
        GABLProject(data=before, corrections={"c_extra": (scalar, {})})

    pd.testing.assert_frame_equal(project.data, before)
    assert "c_extra" not in project.corrections

    project.set_correction("c_ocean", prediction)
    project.refresh_corrections()
    np.testing.assert_array_equal(project.data.c_ocean, prediction.quantity.magnitude)
    np.testing.assert_array_equal(project.data.g_result, before.g_result)

    # Unrelated corrections can carry model and station metadata too.
    bias = 1 * u.uGal
    bias = Measurement(bias, {"point": "A", "model": "Synthetic"})
    project.set_correction("c_bias", bias)
    np.testing.assert_array_equal(project.data.g_result, before.g_result + 1)


def test_loading_at_a_station_without_separate_header_elevation(project):
    station = OceanLoadingHarmonics(
        point="B",
        latitude_deg=48,
        longitude_deg=15,
        height_above_sea_m=250,
        model="Synthetic",
        method="Example",
        mass_policy="native",
        constituents=("S2",),
        coefficients_uGal=(1j,),
    )
    geometry = dict(latitude=48 * u.deg, longitude=15 * u.deg, elevation=0.25 * u.km)

    result = corrections.ocean_loading(project.time, **geometry, harmonics=station)

    np.testing.assert_array_equal(
        result.quantity.m_as(u.uGal),
        ocean_loading(project.time, station).quantity.m_as(u.uGal),
    )
    with pytest.raises(TypeError, match="OceanLoadingHarmonics"):
        corrections.ocean_loading(project.time, **geometry, harmonics={})
    with pytest.raises(ValueError, match="UTC drop times"):
        corrections.ocean_loading(project.time[0], **geometry, harmonics=station)


def test_pole_replaces_instrument_term_using_station_geometry(project):
    original = project.data.copy()
    xp, yp = get_polar_motion(project.time)
    # Compute the WGS84 meridian section independently at 48 degrees north.
    phi = np.deg2rad(48)
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    n = 6378137 / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    rho = (n + 280) * np.cos(phi)
    z = (n * (1 - e2) + 280) * np.sin(phi)
    radius = np.hypot(rho, z) * u.m
    latitude = np.arctan2(z, rho) * u.rad
    expected = polar_motion_correction(
        xp.quantity, yp.quantity, latitude, 15 * u.deg, radius
    )

    project.set_correction("c_polar", corrections.polar_motion, **STATION)

    retained = ["g", "lat", "lon", "height", "c_tide", "c_ocean"]
    pd.testing.assert_frame_equal(project.data[retained], original[retained])
    for name, angle in (("xp", xp), ("yp", yp)):
        np.testing.assert_array_equal(
            project.quantity(name).m_as(u.arcsec), angle.quantity.m_as(u.arcsec)
        )
        assert project.metadata(name) == angle.metadata
    np.testing.assert_allclose(
        project.data.c_polar, expected.magnitude, atol=1e-12, rtol=0
    )
    np.testing.assert_array_equal(
        project.data.g_result,
        original.g + original.c_tide + original.c_ocean + expected.magnitude,
    )

    meta = project.metadata("c_polar")
    assert meta["earth_orientation"]["status"] == "final"
    assert meta["inputs_sha256"] == xp.metadata["inputs_sha256"]
    assert meta["ellipsoidal_height_m"] == 280
    assert meta["radius_m"] == pytest.approx(radius.m_as(u.m), abs=1e-8)
    assert meta["geocentric_latitude_deg"] == pytest.approx(
        latitude.m_as(u.deg), abs=1e-12
    )


@pytest.mark.parametrize("latitude", [-90, 0, 90])
def test_polar_motion_limits_retain_station_longitude(project, latitude):
    # The WGS84 radius at either endpoint of the meridian quadrant
    # is the corresponding semi-axis plus ellipsoidal height.
    expected = 6356752.314245179 if latitude else 6378137
    result = corrections.polar_motion(
        project.time, latitude * u.deg, -175 * u.deg, -250 * u.cm
    )
    meta = result.correction.metadata
    assert meta["radius_m"] == pytest.approx(expected - 2.5, abs=1e-8)
    assert meta["longitude_deg"] == -175
    assert meta["geocentric_latitude_deg"] == latitude
    # sin(2 phi) vanishes, up to round-off at ±pi.
    np.testing.assert_allclose(
        result.correction.quantity.m_as(u.uGal), 0, rtol=0, atol=1e-14
    )


def test_refresh_poles_updates_dependent_terms_atomically(project, monkeypatch):
    def dependent(xp):
        if np.any(xp > 0.9 * u.arcsec):
            raise ValueError("unexpected pole")
        return xp.m_as(u.arcsec) * u.uGal

    project.set_correction("c_other", dependent, xp="xp")
    project.set_correction("c_polar", corrections.polar_motion, **STATION)
    np.testing.assert_array_equal(project.data.c_other, project.data.xp)
    before = project.data.copy()
    meta = project.metadata("xp")
    original = get_polar_motion

    def revised(time, **kwargs):
        xp, yp = original(time, **kwargs)
        xp.quantity[:] = 1 * u.arcsec
        xp.metadata["revision"] = True
        return xp, yp

    monkeypatch.setattr(corrections, "get_polar_motion", revised)
    with pytest.raises(ValueError, match="unexpected pole"):
        project.refresh_corrections("c_polar")
    pd.testing.assert_frame_equal(project.data, before)
    assert project.metadata("xp") == meta

    project.del_correction("c_other")
    project.refresh_corrections("c_polar")
    np.testing.assert_array_equal(project.data.xp, 1)
    assert project.metadata("xp")["revision"]
    assert not project.data.c_polar.equals(before.c_polar)


@pytest.mark.parametrize(
    ("name", "model"),
    [("c_tide", corrections.solid_earth_tide), ("c_polar", corrections.polar_motion)],
)
def test_model_rejects_invalid_inputs_without_changing_project(project, name, model):
    original = project.data.copy()
    for key, invalid in (
        ("time", project.time.to_scale("tt")),
        ("latitude", [48, 48] * u.deg),
        ("latitude", (48 + 1j) * u.deg),
        ("latitude", [48, 49, 48] * u.deg),
        ("longitude", 181 * u.deg),
        ("ellipsoidal_height", "height"),
        ("ellipsoidal_height", np.nan * u.m),
        ("earth_orientation", "automatic"),
    ):
        with pytest.raises(ValueError):
            project.set_correction(name, model, **{**STATION, key: invalid})

    with pytest.raises(TypeError, match="ellipsoidal_height"):
        project.set_correction(
            name, model, time="time", latitude="lat", longitude="lon"
        )
    with pytest.raises(ValueError, match=name):
        project.set_correction("c_extra", model, **STATION)

    pd.testing.assert_frame_equal(project.data, original)
    assert project.corrections[name] == (name, {})


def test_wrapping_pole_lookup_cannot_add_another_term(project):
    original = project.data.copy()

    def wrapper(**kwargs):
        return corrections.polar_motion(**kwargs)

    with pytest.raises(ValueError, match="directly as c_polar"):
        project.set_correction("c_other", wrapper, **STATION)

    pd.testing.assert_frame_equal(project.data, original)


def test_coordinate_edits_refresh_both_providers(project):
    project.set_correction("c_tide", corrections.solid_earth_tide, **STATION)
    project.set_correction("c_polar", corrections.polar_motion, **STATION)
    original = project.data.copy()

    project.add_quantity_column("lon", np.pi / 6 * u.rad)

    for name in ("c_tide", "c_polar"):
        assert project.metadata(name)["longitude_deg"] == pytest.approx(30)
        assert not project.data[name].equals(original[name])
    pd.testing.assert_series_equal(project.data.c_ocean, original.c_ocean)

    before = project.data.copy()
    with pytest.raises(ValueError, match="latitude"):
        project.add_quantity_column("lat", [48, 48, 49] * u.deg)
    pd.testing.assert_frame_equal(project.data, before)


@pytest.mark.parametrize("remove", [True, False], ids=["remove", "replace"])
def test_switching_back_restores_inputs_in_drop_order(project, remove):
    xp = [110, 120, 130] * u.mas
    xp = Measurement(xp, {"source": "measured"})
    project.add_quantity_column("xp", xp)
    source, kwargs = GABLProject().corrections["c_polar"]
    project.set_correction("c_polar", source, **kwargs)
    project.set_correction("c_check", lambda x: x.m_as(u.arcsec) * u.uGal, x="xp")
    expected = project.data.sort_index(kind="stable")

    project.set_correction("c_polar", corrections.polar_motion, **STATION)
    project.data = project.data.sort_index(kind="stable")
    with pytest.raises(ValueError, match="xp and yp"):
        project.add_quantity_column("xp", 0.1 * u.arcsec)
    project.refresh_corrections()

    if remove:
        project.del_correction("c_polar")
        assert "c_polar" not in project.columns
    else:
        project.set_correction("c_polar", source, **kwargs)
        pd.testing.assert_series_equal(project.data.c_polar, expected.c_polar)

    assert project.quantity("xp").units == u.mas
    assert project.metadata("xp") == xp.metadata
    for name in ("xp", "yp", "c_check"):
        pd.testing.assert_series_equal(project.data[name], expected[name])


def test_poles_without_instrument_inputs(project):
    project.data = project.data.drop(columns=["xp", "yp"])
    project.set_correction("c_polar", corrections.polar_motion, **STATION)
    project.del_correction("c_polar")

    assert "xp" not in project.data
    assert "yp" not in project.data


def test_forecasts_require_separate_opt_ins(project):
    # Use the last complete UTC day in the installed Bulletin A.
    bulletin = read_iers_a(iers.IERS_A_FILE, version=iers.__version__)
    start = pd.Timestamp("1858-11-17") + pd.Timedelta(days=bulletin.mjd[-2])
    project.data.index = pd.date_range(start, periods=3, freq="min")
    original = project.data.copy()

    with pytest.raises(ValueError, match="final IERS B"):
        project.set_correction("c_polar", corrections.polar_motion, **STATION)
    pd.testing.assert_frame_equal(project.data, original)

    project.set_correction(
        "c_polar", corrections.polar_motion, earth_orientation="predicted", **STATION
    )
    before = project.data.copy()
    with pytest.raises(ValueError, match="final IERS B"):
        project.set_correction("c_tide", corrections.solid_earth_tide, **STATION)
    with pytest.raises(ValueError, match="rapid"):
        project.set_correction(
            "c_tide", corrections.solid_earth_tide, earth_orientation="rapid", **STATION
        )
    pd.testing.assert_frame_equal(project.data, before)

    project.set_correction(
        "c_tide", corrections.solid_earth_tide, earth_orientation="predicted", **STATION
    )
    for name in ("c_tide", "c_polar", "xp", "yp"):
        meta = project.metadata(name)
        assert meta["earth_orientation"]["status"] == "predicted"
        assert "iers_a" in meta["inputs_sha256"]


def test_solid_tide_cannot_be_counted_twice(project):
    prediction = solid_earth_tide(project.time, 48 * u.deg, 15 * u.deg, 280 * u.m)
    assert prediction.metadata["effect"] == "solid_earth_tide"
    legacy = Measurement(prediction.quantity, prediction.metadata)
    legacy.metadata.pop("effect")
    project.set_correction("c_tide", prediction)
    project.add_quantity_column("preview", prediction)
    before = project.data.copy()

    for source in (
        prediction,
        legacy,
        "preview",
        project.data.preview.copy(),
        lambda: project.data.preview,
        lambda: project.data.c_tide,
        lambda: prediction,
    ):
        with pytest.raises(ValueError, match="c_tide"):
            project.set_correction("c_extra", source)
        pd.testing.assert_frame_equal(project.data, before)
        assert "c_extra" not in project.corrections
