"""Geometric and numerical controls for station-centred coastal integration."""

import csv
from dataclasses import replace
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
import shapefile
import shapely
from scipy.integrate import quad
from thegeodesy.referencing import Epoch

from gmeterpy.cli import otl
from gmeterpy.io import read_blq
from gmeterpy.models.ocean_loading import (
    _coastline,
    _eot20,
    eot20_harmonics,
    ocean_loading,
)
from gmeterpy.models.ocean_loading._convolution import gravity_weights, station_weights
from gmeterpy.models.ocean_loading._local import local_attraction
from gmeterpy.models.ocean_loading._regional import _water_nodes, regional_water

ATLAS = Path(__file__).parent / "data" / "ocean_tides.zip"
STATION = dict(point="Island", latitude_deg=0, longitude_deg=0, height_above_sea_m=25)


@pytest.fixture
def shoreline(tmp_path, monkeypatch):
    # One square island at Greenwich and another split at the date line.
    stream = BytesIO()
    with shapefile.Writer(shp=stream, shapeType=shapefile.POLYGON) as writer:
        for west, east in [(-0.1, 0.1), (179, 180), (-180, -179)]:
            writer.poly([[(west, -1), (west, 1), (east, 1), (east, -1), (west, -1)]])
    data = stream.getvalue()
    product = replace(_coastline._GSHHG, digest=sha256(data).hexdigest())
    monkeypatch.setattr(_coastline, "_GSHHG", product)

    path = tmp_path / "GSHHS_f_L1.shp"
    path.write_bytes(data)
    archive = tmp_path / "gshhg.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output:
        output.writestr("GSHHS_shp/f/GSHHS_f_L1.shp", data)
    return archive


@pytest.fixture
def atlas(monkeypatch):
    monkeypatch.setattr(_eot20, "_LAT", np.linspace(-90, 90, 5))
    monkeypatch.setattr(_eot20, "_LON", np.linspace(0, 360, 9))
    return ATLAS


def test_regional_distances_follow_each_constituent_mask(shoreline, atlas, monkeypatch):
    monkeypatch.setattr(_eot20, "_LON", np.linspace(0, 360, 361))

    def fields(grid, wave):
        height = np.zeros((5, 361))
        # The only Mf donor lies one degree east of the other waves.
        height[2, 1 if wave == "MF" else 0] = 1
        return height, np.zeros_like(height), height, np.zeros_like(height)

    monkeypatch.setattr(_eot20, "_fields", fields)
    site = eot20_harmonics(atlas, **STATION, coastline=shoreline, diagnostics=True)

    distances = {row.constituent: row.max_extrapolation_km for row in site.diagnostics}
    assert 79 < distances["M2"] < 81
    assert distances["MF"] > 180
    assert distances["MF"] == site.max_extrapolation_km


def test_global_weights_are_complementary_to_the_regional_mesh():
    lat = np.array([-0.125, 0, 0.125])
    lon = np.linspace(0, 360, 2881)
    distance = np.deg2rad(lon[1:8]) * 6_371_000
    taper = np.clip((distance - 40_000) / 40_000, 0, 1)
    expected = np.sin(np.pi * taper / 2) ** 2

    full, _, _ = station_weights(lat, lon, 0, 0, 300, 0)
    far, excluded, _ = station_weights(lat, lon, 0, 0, 300, 90_000, regional=True)

    assert excluded is None
    assert np.isfinite(far).all()
    assert far[1, 0] == far[1, -1] == 0
    np.testing.assert_allclose(far[1, 1:8], full[1, 1:8] * expected, rtol=1e-13)


def test_half_ocean_area_converges_to_spherical_integral():
    # Exactly half of every ring is wet. Integrate its tapered surface
    # area independently instead of sharing midpoint and azimuth weights.
    land = partial(shapely.contains_xy, shapely.box(-2, -2, 0, 2))
    radius = 6_371_000

    def strip(distance):
        area = np.sin(distance / radius) / (4 * radius)
        if distance <= 40_000:
            return area
        return area * np.cos(np.pi * (distance - 40_000) / 80_000) ** 2

    expected, _ = quad(strip, 0, 80_000, points=[40_000], epsabs=1e-15)
    coarse = _water_nodes(land, 0, 0, resolution=1)[3]
    _, longitude, angle, area, _ = _water_nodes(land, 0, 0)

    assert area.size == 641 * 360
    assert np.all(longitude > 0)
    assert np.all((angle > 0) & (angle * radius < 80_000))
    assert abs(area.sum() - expected) < abs(coarse.sum() - expected) / 3
    assert area.sum() == pytest.approx(expected, rel=4e-5)


def test_nearby_attraction_at_sensor_height():
    # A one-centimetre tide covers half of every ring. Subtracting the
    # sea-level result cancels the common elastic response.
    land = partial(shapely.contains_xy, shapely.box(-2, -2, 0, 2))
    radius = 6_371_000
    height = 500

    def attraction(distance, elevation):
        angle = distance / radius
        horizontal = radius * np.sin(angle)
        vertical = elevation + 2 * radius * np.sin(angle / 2) ** 2
        mass_per_metre = np.pi * horizontal * 0.01 * 1027
        separation = np.hypot(horizontal, vertical)
        return 1e8 * 6.67428e-11 * mass_per_metre * vertical / separation**3

    def difference(distance):
        fraction = np.clip((distance - 40_000) / 40_000, 0, 1)
        taper = np.cos(np.pi * fraction / 2) ** 2
        return taper * (attraction(distance, height) - attraction(distance, 0))

    expected, _ = quad(difference, 0, 80_000, points=[height, 40_000])
    _, _, angle, area, _ = _water_nodes(land, 0, 0)
    chord = 2 * np.sin(angle / 2)
    elevated = gravity_weights(chord, area, height)
    surface = gravity_weights(chord, area, 0)

    assert (elevated - surface).sum() == pytest.approx(expected, rel=5e-5)


def test_two_copies_of_greenwich_and_wave_specific_support():
    land = partial(shapely.contains_xy, shapely.box(-0.1, -1, 0.1, 1))
    latitude = np.array([-2.5, 0, 2.5])
    water = regional_water(land, latitude, np.array([0, 180, 360]), 0, 0.1, 25)
    heights = np.array([[6, 0, -8j]])

    both, gap = water.integrate(heights, "M2")
    one, _ = water.integrate(np.array([[0, 0, -8j]]), "MF")
    cancelled, _ = water.integrate(np.array([[1.0, 0.0, -1.0]]), "MM")
    supported_zero, _ = water.integrate(
        np.array([[0, 0, -8j]]), "M2", support=np.array([[True, False, True]])
    )

    assert water.rows == slice(1, 2)
    assert both == pytest.approx(water.weights.sum() * (3 - 4j))
    assert one == pytest.approx(water.weights.sum() * -8j)
    assert supported_zero == pytest.approx(water.weights.sum() * -4j)
    assert cancelled == 0j
    assert gap > 0
    np.testing.assert_array_equal(heights, [[6, 0, -8j]])
    with pytest.raises(ValueError, match="regional ocean heights for MM"):
        water.integrate(np.array([[0, 1, 0]]), "MM")


def test_extracted_and_zipped_shorelines_span_date_line(shoreline, atlas):
    geometry = shoreline.with_name("GSHHS_f_L1.shp")
    east = {**STATION, "longitude_deg": 180}
    west = {**STATION, "longitude_deg": -180}

    a = eot20_harmonics(atlas, coastline=shoreline, **east)
    b = eot20_harmonics(atlas, coastline=geometry, **west)
    inland = eot20_harmonics(atlas, **east)

    assert a.coefficients_uGal == b.coefficients_uGal == inland.coefficients_uGal
    assert a.source_sha256 == b.source_sha256
    assert a.max_extrapolation_km == b.max_extrapolation_km == 0
    assert inland.max_extrapolation_km is None


def test_coastline_enables_local_water_and_records_provenance(
    shoreline, atlas, tmp_path, capsys
):
    with pytest.raises(ValueError, match="within 90 km"):
        eot20_harmonics(atlas, **STATION)
    output = tmp_path / "site.blq"
    args = [
        "--model",
        "eot20",
        str(atlas),
        str(output),
        "--coastline",
        str(shoreline),
        "--station",
        "Island",
        "--lat",
        "0",
        "--lon",
        "0",
        "--height",
        "25",
    ]

    site = eot20_harmonics(atlas, coastline=shoreline, **STATION)
    prediction = ocean_loading(Epoch.from_iso("2020-06-01T12:00:00", scale="utc"), site)
    otl.main(args)
    table = read_blq(output)
    restored = table.gravity_harmonics("Island")

    assert 79 < site.max_extrapolation_km < 80
    assert f"{site.max_extrapolation_km:.3f} km" in capsys.readouterr().err
    assert prediction.metadata["max_extrapolation_km"] == site.max_extrapolation_km
    assert dict(site.source_sha256)["GSHHS_f_L1.shp"] == _coastline._GSHHG.digest
    assert f"SHA256 GSHHS_f_L1.shp {_coastline._GSHHG.digest}" in table.comments
    assert (
        f"Maximum regional extrapolation {site.max_extrapolation_km:.6f} km"
        in table.comments
    )
    assert (
        "GSHHG 2.3.7" in site.method
        and f"Integration method: {site.method}" in table.comments
    )
    assert abs(site.coefficients_uGal[0]) > 0
    by_wave = dict(zip(restored.constituents, restored.coefficients_uGal, strict=True))
    np.testing.assert_allclose(
        [by_wave[w] for w in site.constituents], site.coefficients_uGal, atol=1e-14
    )
    with pytest.raises(ValueError, match="extrapolation distance"):
        replace(site, max_extrapolation_km=np.nan)


def _local_blq(atlas, output, shoreline, survey, gauge, *, longitude, radius, extra=()):
    options = [
        "--model=eot20",
        str(atlas),
        str(output),
        "--station=Island",
        "--lat=0",
        f"--lon={longitude}",
        "--height=25",
        f"--coastline={shoreline}",
        f"--local-shoreline={survey}",
        f"--local-radius={radius}",
        *extra,
    ]
    if gauge is not None:
        options.append(f"--tide-gauge={gauge}")
    otl.main(options)
    return read_blq(output)


@pytest.mark.parametrize("with_gauge", [False, True])
def test_full_local_blq_and_diagnostics(shoreline, atlas, tmp_path, with_gauge, capsys):
    station = dict(STATION, longitude_deg=0.099, coastline=shoreline)
    survey = tmp_path / "land.geojson"
    survey.write_text(shapely.to_geojson(shapely.box(0, -0.1, 0.0992, 0.1)))
    gauge = None
    if with_gauge:
        gauge = tmp_path / "harbour.csv"
        gauge.write_text("constituent,amplitude_m,greenwich_lag_deg\nM2,0.8,90\n")
    output = tmp_path / "site.blq"
    report = tmp_path / "waves.csv"

    regional = eot20_harmonics(atlas, **station)
    site = eot20_harmonics(
        atlas,
        **station,
        local_integration="full",
        local_shoreline=survey,
        local_radius_m=2000,
        tide_gauge=gauge,
    )
    table = _local_blq(
        atlas,
        output,
        shoreline,
        survey,
        gauge,
        longitude=0.099,
        radius=2000,
        extra=["--local-integration", "full", "--diagnostics", str(report)],
    )
    restored = table.gravity_harmonics("Island")
    by_wave = dict(zip(restored.constituents, restored.coefficients_uGal, strict=True))
    with report.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))

    assert "Full local integration within 2000.0 m" in site.method
    source = "M2 from gauge harmonics" if with_gauge else "with atlas heights"
    assert source in site.method
    assert f"Integration method: {site.method}" in table.comments
    assert "Maximum regional and local extrapolation" in capsys.readouterr().err
    assert ("tide_gauge.csv" in dict(site.source_sha256)) is with_gauge
    for label, digest in site.source_sha256:
        assert f"SHA256 {label} {digest}" in table.comments

    def term(record, name):
        return complex(
            float(record[f"{name}_uGal_real"]), float(record[f"{name}_uGal_imag"])
        )

    for wave, original, value, row in zip(
        site.constituents,
        regional.coefficients_uGal,
        site.coefficients_uGal,
        records,
        strict=True,
    ):
        assert value != original
        assert by_wave[wave] == pytest.approx(value, abs=1e-12)
        assert row["constituent"] == wave
        if with_gauge and wave == "M2":
            assert row["local_source"] == "gauge"
            assert row["max_local_extrapolation_km"] == ""
        else:
            assert row["local_source"] == "atlas"
            assert 12 < float(row["max_local_extrapolation_km"]) < 14

        parts = ("surface_attraction", "elastic", "height_increment")
        assert term(row, "removed_inner_height") == term(row, "local_attraction") == 0
        assert all(abs(term(row, f"local_{name}")) > 0 for name in parts)
        total = sum(term(row, name) for name in parts)
        assert total == pytest.approx(value, abs=1e-11)
        assert term(row, "gravity") == value


def test_full_local_gauge_overrides_only_supplied_waves(shoreline, atlas, tmp_path):
    survey = tmp_path / "land.geojson"
    survey.write_text(shapely.to_geojson(shapely.box(0, -0.1, 0.0992, 0.1)))
    gauge = tmp_path / "harbour.csv"
    gauge.write_text("constituent,amplitude_m,greenwich_lag_deg\nM2,0.8,90\n")
    options = dict(
        STATION,
        longitude_deg=0.099,
        coastline=shoreline,
        local_integration="full",
        local_shoreline=survey,
        local_radius_m=2000,
        diagnostics=True,
    )

    atlas_only = eot20_harmonics(atlas, **options)
    mixed = eot20_harmonics(atlas, **options, tide_gauge=gauge)
    wet = eot20_harmonics(
        atlas,
        **options,
        tide_gauge=gauge,
        mass_policy="wet",
        spherical_harmonic_degree=0,
    )

    # This atlas has a single wet height per wave. Under the wet policy
    # it vanishes on all meshes. The observed tide remains unchanged.
    for source, row, balanced in zip(
        atlas_only.diagnostics, mixed.diagnostics, wet.diagnostics, strict=True
    ):
        assert source.local_source == "atlas"
        assert abs(source.local_surface_attraction_uGal) > 0
        assert abs(source.local_elastic_uGal) > 0
        assert abs(source.local_height_increment_uGal) > 0
        assert abs(balanced.mass_residual_cm) < 1e-12
        if row.constituent == "M2":
            assert row.local_source == balanced.local_source == "gauge"
            assert row.max_local_extrapolation_km is None
            assert row.local_height_increment_uGal.imag < 0
            assert row.local_surface_attraction_uGal == balanced.surface_attraction_uGal
            assert row.local_elastic_uGal == balanced.elastic_uGal
            assert row.local_height_increment_uGal == balanced.height_increment_uGal
        else:
            assert row == source
            assert balanced.gravity_uGal == pytest.approx(0j, abs=1e-12)

    np.testing.assert_allclose(
        [row.gravity_uGal for row in wet.diagnostics], wet.coefficients_uGal, atol=1e-11
    )


def test_local_attraction_round_trip_and_unselected_waves(shoreline, atlas, tmp_path):
    # GSHHG places the station 111 m west of the sea. The detailed
    # coastline places the same wall about 22 m east of the station.
    station = {**STATION, "longitude_deg": 0.099}
    survey = tmp_path / "land.geojson"
    survey.write_text(shapely.to_geojson(shapely.box(0, -0.1, 0.0992, 0.1)))
    gauge = tmp_path / "harbour.csv"
    gauge.write_text("constituent,amplitude_m,greenwich_lag_deg\nM2,0.8,90\n")
    output = tmp_path / "site.blq"

    regional = eot20_harmonics(atlas, coastline=shoreline, **station)
    site = eot20_harmonics(
        atlas,
        coastline=shoreline,
        local_shoreline=survey,
        tide_gauge=gauge,
        local_radius_m=2000,
        **station,
    )
    table = _local_blq(
        atlas, output, shoreline, survey, gauge, longitude=0.099, radius=2000
    )
    restored = table.gravity_harmonics("Island")

    assert site.constituents == regional.constituents
    assert site.max_extrapolation_km == regional.max_extrapolation_km
    assert "Local height attraction within 2000.0 m for M2" in site.method
    assert f"Integration method: {site.method}" in table.comments
    assert "SSA" not in restored.constituents
    assert "MM" in restored.constituents and "MF" in restored.constituents
    for label, path in (("local_shoreline.geojson", survey), ("tide_gauge.csv", gauge)):
        digest = sha256(path.read_bytes()).hexdigest()
        assert dict(site.source_sha256)[label] == digest
        assert f"SHA256 {label} {digest}" in table.comments
        assert str(path) not in output.read_text()

    by_wave = dict(zip(restored.constituents, restored.coefficients_uGal, strict=True))
    for wave, original, new in zip(
        site.constituents,
        regional.coefficients_uGal,
        site.coefficients_uGal,
        strict=True,
    ):
        assert by_wave[wave] == pytest.approx(new, abs=1e-12)
        if wave == "M2":
            assert abs(new - original) > 1
        else:
            assert new == original

    time = Epoch.from_iso("2020-06-01T12:00:00", scale="utc")
    correction = ocean_loading(time, site)
    assert correction.metadata["method"] == site.method
    assert ocean_loading(time, restored).quantity.magnitude == pytest.approx(
        correction.quantity.magnitude
    )


def test_spherical_harmonics_keep_regional_and_gauge_effects(
    shoreline, atlas, tmp_path
):
    # The only wet atlas node lies inside 40 km. The regional model
    # replaces it entirely, including when the global cutoff is zero.
    station = dict(STATION, longitude_deg=0.099, coastline=shoreline)
    survey = tmp_path / "land.geojson"
    survey.write_text(shapely.to_geojson(shapely.box(0, -0.1, 0.0992, 0.1)))
    gauge = tmp_path / "harbour.csv"
    gauge.write_text("constituent,amplitude_m,greenwich_lag_deg\nM2,0.8,90\n")
    local = dict(local_shoreline=survey, tide_gauge=gauge, local_radius_m=2000)

    spatial = eot20_harmonics(atlas, **station, **local)
    spectral = eot20_harmonics(atlas, **station, **local, spherical_harmonic_degree=0)
    detailed = eot20_harmonics(
        atlas, **station, **local, spherical_harmonic_degree=0, diagnostics=True
    )
    balanced = eot20_harmonics(
        atlas,
        **station,
        **local,
        spherical_harmonic_degree=0,
        mass_policy="wet",
        diagnostics=True,
    )

    assert spatial.coefficients_uGal == spectral.coefficients_uGal
    assert replace(detailed, diagnostics=()) == spectral
    assert spatial.source_sha256 == spectral.source_sha256
    assert spatial.max_extrapolation_km == spectral.max_extrapolation_km
    assert "degree and order 0" in spectral.method
    assert "Local height attraction" in spectral.method

    # Removing the single donor's mean leaves a wet node of zero
    # height. Only the independent M2 gauge attraction should remain.
    gauge_effect = local_attraction(survey, gauge, 2000, 0, 0.099, 25).effects_uGal
    expected = [gauge_effect.get(wave, 0j) for wave in balanced.constituents]
    assert balanced.max_extrapolation_km == spatial.max_extrapolation_km
    np.testing.assert_allclose(balanced.coefficients_uGal, expected, atol=1e-12, rtol=0)
    for row, wet, value in zip(
        detailed.diagnostics,
        balanced.diagnostics,
        spatial.coefficients_uGal,
        strict=True,
    ):
        assert row.gravity_uGal == pytest.approx(value, abs=1e-12)
        assert row.max_extrapolation_km == spatial.max_extrapolation_km
        assert row.local_attraction_uGal == wet.local_attraction_uGal
        assert row.local_attraction_uGal == gauge_effect.get(row.constituent, 0j)
        assert abs(wet.removed_inner_height_uGal) < 1e-12
        assert wet.gravity_uGal == pytest.approx(wet.local_attraction_uGal, abs=1e-12)
        if row.constituent == "M2":
            assert abs(row.removed_inner_height_uGal) > 0
        else:
            assert row.removed_inner_height_uGal == 0


def test_local_water_with_dry_regional_mesh(shoreline, atlas, tmp_path):
    station = {**STATION, "longitude_deg": 180}
    survey = tmp_path / "island.geojson"
    island = shapely.MultiPolygon(
        [
            shapely.box(179.999, -0.001, 180, 0.001),
            shapely.box(-180, -0.001, -179.999, 0.001),
        ]
    )
    survey.write_text(shapely.to_geojson(island))
    gauge = tmp_path / "harbour.csv"
    gauge.write_text("constituent,amplitude_m,greenwich_lag_deg\nO1,1,90\n")

    regional = eot20_harmonics(atlas, coastline=shoreline, **station)
    local = eot20_harmonics(
        atlas,
        coastline=shoreline,
        local_shoreline=survey,
        tide_gauge=gauge,
        local_radius_m=1000,
        diagnostics=True,
        **station,
    )

    assert local.max_extrapolation_km == 0
    i = local.constituents.index("O1")
    delta = local.coefficients_uGal[i] - regional.coefficients_uGal[i]
    assert delta.real == pytest.approx(0, abs=1e-12)
    assert delta.imag < 0
    assert local.diagnostics[i].max_extrapolation_km == 0
    assert local.diagnostics[i].removed_inner_height_uGal == 0
    assert local.diagnostics[i].local_attraction_uGal == pytest.approx(delta)


def test_observed_levels_in_blq_keep_the_regional_long_waves(
    shoreline, atlas, tmp_path
):
    survey = tmp_path / "land.geojson"
    survey.write_text(shapely.to_geojson(shapely.box(-0.001, -0.001, 0.001, 0.001)))
    gauge = tmp_path / "levels.csv"
    epochs = Epoch.from_mjd(58849 + np.arange(8800) / 24, scale="utc")
    with gauge.open("w", encoding="utf-8") as stream:
        stream.write("time_utc,water_level_m\n")
        for timestamp in epochs.isoformat():
            stream.write(f"{timestamp}Z,4.75\n")
    output = tmp_path / "site.blq"

    regional = eot20_harmonics(atlas, coastline=shoreline, **STATION)
    table = _local_blq(
        atlas, output, shoreline, survey, gauge, longitude=0, radius=15000
    )
    restored = table.gravity_harmonics()

    # The fitted datum has no tidal amplitude. The eight major waves lose
    # the regional height increment within 15 km. Mm and Mf retain it.
    values = dict(zip(restored.constituents, restored.coefficients_uGal, strict=True))
    for name, original in zip(
        regional.constituents, regional.coefficients_uGal, strict=True
    ):
        if name in ("MM", "MF"):
            assert values[name] == pytest.approx(original, abs=1e-12)
        else:
            assert abs(values[name] - original) > 1e-6
    assert any("8800 levels" in line for line in table.comments)
    assert any(line.startswith("SHA256 iers_b ") for line in table.comments)


def test_mapped_water_without_donors_leaves_no_blq(shoreline, atlas, tmp_path, capsys):
    # The shore at 179° E has no nearby wet node in the synthetic atlas.
    output = tmp_path / "missing.blq"
    args = [
        "--model",
        "eot20",
        str(atlas),
        str(output),
        "--coastline",
        str(shoreline),
        "--station",
        "Island",
        "--lat",
        "0",
        "--lon",
        "179.1",
        "--height",
        "25",
    ]

    with pytest.raises(SystemExit) as exc:
        otl.main(args)

    assert exc.value.code == 2
    assert "regional ocean heights for Q1" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("longitude", [0.1, 0.3, 100])
def test_reject_shoreline_boundary_and_open_water(shoreline, longitude):
    with pytest.raises(ValueError, match="inside GSHHG land"):
        _coastline.regional_land(shoreline, 0, longitude)


def test_require_full_resolution_geometry(tmp_path):
    archive = tmp_path / "gshhg.zip"
    with ZipFile(archive, "w") as output:
        output.writestr("GSHHS_shp/c/GSHHS_c_L1.shp", b"coarse")

    with pytest.raises(ValueError, match="exactly one"):
        _coastline.regional_land(archive, 0, 0)

    with ZipFile(archive, "a") as output:
        output.writestr("GSHHS_shp/f/GSHHS_f_L1.shp", b"wrong release")

    with pytest.raises(ValueError, match=r"GSHHG 2\.3\.7"):
        _coastline.regional_land(archive, 0, 0)

    archive.write_bytes(b"invalid zip")
    with pytest.raises(ValueError, match="Invalid GSHHG archive"):
        _coastline.regional_land(archive, 0, 0)
