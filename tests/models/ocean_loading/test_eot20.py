"""Artificial ocean loads with known positions, amplitudes and phases."""

import csv
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from math import fsum
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyfive
import pytest

from gmeterpy.cli import otl
from gmeterpy.io import read_blq
from gmeterpy.models.ocean_loading import (
    OceanLoadingDiagnostic,
    _eot20,
    eot20_harmonics,
    gravity_response,
)
from gmeterpy.models.ocean_loading._atlas import HeightIntegral
from gmeterpy.models.ocean_loading._convolution import (
    _area,
    gravity_weights,
    station_weights,
)

OCEAN = Path(__file__).parent / "data" / "ocean_tides.zip"
WAVES = ("Q1", "O1", "P1", "K1", "N2", "M2", "S2", "K2", "MM", "MF")
STATION = dict(point="Test", latitude_deg=0, longitude_deg=180, height_above_sea_m=250)
ARGS = [
    "--model",
    "eot20",
    "--station",
    "Test",
    "--lat",
    "0",
    "--lon",
    "180",
    "--height",
    "250",
]


@pytest.fixture
def atlas(monkeypatch):
    # The synthetic archive has the provider layout on a coarser grid.
    monkeypatch.setattr(_eot20, "_LAT", np.linspace(-90, 90, 5))
    monkeypatch.setattr(_eot20, "_LON", np.linspace(0, 360, 9))
    return OCEAN


def test_antipodal_loads_at_sensor_height(atlas):
    # At the antipode P_n(-1) = (-1)^n. Sum the even and odd coefficients
    # separately, then add the constant tail at a chord length of two.
    response = gravity_response(16384)
    factors = response.elastic_factor
    terms = factors - factors[-1]
    terms[8192:] *= np.cos(np.linspace(0, np.pi / 2, 8193)) ** 2
    elastic = fsum(terms[::2]) - fsum(terms[1::2]) + factors[-1] / 2

    # Each Greenwich half-cell spans 22.5° in longitude. The combined
    # height is 3 - 4i cm for Q1, increasing by this amount for each wave.
    area_fraction = np.sin(np.pi / 8) / 8
    heights = (3 - 4j) * np.arange(1, 11)
    radius = 6_371_000
    mass = heights * 0.01 * 1027 * 4 * np.pi * radius**2 * area_fraction
    attraction = 1e8 * 6.67428e-11 * mass / (2 * radius + 250) ** 2
    deformation = heights * area_fraction * 0.43068002958866636 * elastic

    site = eot20_harmonics(atlas, **STATION, recorded_elevation_m=252)

    assert site.model == "EOT20 v1.0.0"
    assert site.mass_policy == "native"
    assert site.recorded_elevation_m == 252
    assert site.constituents == WAVES
    np.testing.assert_allclose(
        site.coefficients_uGal, attraction + deformation, atol=2e-11, rtol=0
    )
    with ZipFile(atlas) as ocean:
        hashes = {
            Path(n).name: sha256(ocean.read(n)).hexdigest() for n in ocean.namelist()
        }
    assert dict(site.source_sha256) == {**dict(response.source_sha256), **hashes}


@pytest.mark.parametrize("degree", [None, 0, 3])
def test_diagnostics_separate_direct_elastic_and_height_terms(atlas, degree):
    # At the antipode P_n(-1) alternates in sign. For spatial convolution
    # the sea-level direct attraction is half the degree-zero scale.
    area = np.sin(np.pi / 8) / 8
    load = area * (3 - 4j) * np.arange(1, 11)
    response = gravity_response(degree or 0)
    scale = response.direct[0].magnitude
    increment = scale * (2 / (2 + 250 / 6_371_000) ** 2 - 0.5)
    if degree is None:
        surface = scale / 2
        elastic = gravity_weights(2.0, 1, 0) - surface
    else:
        factors = (-1.0) ** response.degree * (2 * response.degree + 1)
        surface = factors @ response.direct.magnitude
        elastic = factors @ response.elastic.magnitude

    regular = eot20_harmonics(atlas, **STATION, spherical_harmonic_degree=degree)
    detailed = eot20_harmonics(
        atlas, **STATION, spherical_harmonic_degree=degree, diagnostics=True
    )

    assert not regular.diagnostics
    assert replace(detailed, diagnostics=()) == regular
    for row, wave, z, value in zip(
        detailed.diagnostics, WAVES, load, regular.coefficients_uGal, strict=True
    ):
        assert isinstance(row, OceanLoadingDiagnostic)
        assert row.constituent == wave
        assert row.max_extrapolation_km is None
        assert row.wet_fraction == pytest.approx(area)
        assert row.wet_mean_cm == pytest.approx(z / area)
        assert row.applied_mean_cm == 0j
        assert row.mass_residual_cm == pytest.approx(z)
        assert row.surface_attraction_uGal == pytest.approx(surface * z, abs=1e-14)
        assert row.elastic_uGal == pytest.approx(elastic * z, abs=1e-14)
        assert row.height_increment_uGal == pytest.approx(increment * z, abs=1e-14)
        assert row.removed_inner_height_uGal == row.local_attraction_uGal == 0j
        assert row.gravity_uGal == pytest.approx(value, abs=1e-14)

    with pytest.raises(ValueError, match="constituent order"):
        replace(detailed, diagnostics=detailed.diagnostics[::-1])
    with pytest.raises(ValueError, match="tuple"):
        replace(detailed, diagnostics=list(detailed.diagnostics))


def test_complex_wet_mean_spans_strips_and_uses_spherical_areas(atlas, monkeypatch):
    # The equatorial cell straddles the Greenwich seam. Its area is
    # twice that of the cell at 60° N in the next latitude strip.
    monkeypatch.setattr(_eot20, "_LAT", np.linspace(-90, 90, 181))
    heights = np.zeros((181, 9), dtype=complex)
    heights[90, [0, -1]] = 3 - 4j
    heights[150, 2] = 2j
    fields = heights.real, -heights.imag, abs(heights), -np.angle(heights, deg=True)
    monkeypatch.setattr(_eot20, "_fields", lambda *_: fields)

    # The complex mean is 2 - 2i cm. Only the two wet cells contribute.
    area = np.sin(np.deg2rad(0.5)) / 8
    expected = (1 - 2j) * gravity_weights(2.0, area, 0)
    expected += (-2 + 4j) * gravity_weights(np.sqrt(2), area / 2, 0)

    # The two loads have opposite area integrals. At separations of
    # 180° and 90°, the differences in P1 and P2 are -1 and 3/2.
    response = gravity_response(2)
    factors = area * (1 - 2j) * np.array([0, -3, 7.5])
    spectral = factors @ response.total.magnitude
    station = dict(STATION, height_above_sea_m=0)

    spatial = eot20_harmonics(atlas, **station, mass_policy="wet")
    degree_zero = eot20_harmonics(
        atlas, **station, mass_policy="wet", spherical_harmonic_degree=0
    )
    degree_two = eot20_harmonics(
        atlas,
        **station,
        mass_policy="wet",
        spherical_harmonic_degree=2,
        diagnostics=True,
    )

    assert spatial.mass_policy == degree_zero.mass_policy == "wet"
    np.testing.assert_allclose(spatial.coefficients_uGal, expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(degree_zero.coefficients_uGal, 0, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        degree_two.coefficients_uGal, spectral, atol=1e-14, rtol=0
    )
    for row in degree_two.diagnostics:
        assert row.wet_fraction == pytest.approx(1.5 * area)
        assert row.wet_mean_cm == pytest.approx(2 - 2j)
        assert row.applied_mean_cm == row.wet_mean_cm
        assert abs(row.mass_residual_cm) < 1e-15
        assert row.height_increment_uGal == 0
        assert row.surface_attraction_uGal == pytest.approx(
            factors @ response.direct.magnitude, abs=1e-14
        )
        assert row.elastic_uGal == pytest.approx(
            factors @ response.elastic.magnitude, abs=1e-14
        )
        assert row.gravity_uGal == pytest.approx(spectral, abs=1e-14)


def test_area_caps_and_seam():
    latitude = np.deg2rad(np.linspace(-90, 90, 1441))
    longitude = np.deg2rad(np.linspace(0, 360, 2881))

    area = _area(latitude, longitude)

    assert area.sum() == pytest.approx(1, abs=1e-12)
    np.testing.assert_allclose(area[:, 0] + area[:, -1], area[:, 1])
    cap = (1 - np.cos(np.deg2rad(0.0625))) / 2
    np.testing.assert_allclose(area[[0, -1]].sum(axis=1), cap, atol=1e-15)


def test_exclusion_across_greenwich_and_dry_station():
    lat = np.array([-0.125, 0, 0.125])
    lon = np.linspace(0, 360, 2881)

    weights, excluded, _ = station_weights(lat, lon, 0, 0, 0, 90_000)

    assert np.isfinite(weights).all()
    assert not weights[excluded].any()
    # 0.75° is inside the cap and 0.875° is outside, on either side.
    np.testing.assert_array_equal(excluded[1, :8], [True] * 7 + [False])
    np.testing.assert_array_equal(excluded[1], excluded[1, ::-1])


def test_elevated_attraction_just_outside_the_exclusion():
    # Changing only sensor height cancels the surface deformation. Compute
    # the vertical pull directly from the source-to-sensor vector.
    latitude = np.array([-0.125, 0, 0.125])
    longitude = np.linspace(0, 360, 2881)
    angle = np.deg2rad(0.875)
    radius = 6_371_000
    area = radius**2 * np.deg2rad(0.125) * 2 * np.sin(np.deg2rad(0.0625))
    mass = area * 0.01 * 1027

    def vertical_pull(height):
        down = radius + height - radius * np.cos(angle)
        east = radius * np.sin(angle)
        return 1e8 * 6.67428e-11 * mass * down / np.hypot(down, east) ** 3

    surface, _, _ = station_weights(latitude, longitude, 0, 0, 0, 90_000)
    elevated, _, _ = station_weights(latitude, longitude, 0, 0, 500, 90_000)

    expected = vertical_pull(500) - vertical_pull(0)
    assert elevated[1, 7] - surface[1, 7] == pytest.approx(expected, rel=1e-10)


def test_nested_archive_to_gravity_blq(atlas, tmp_path):
    source = tmp_path / "EOT20.zip"
    output = tmp_path / "site.blq"
    with ZipFile(source, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("load_tides.zip", b"not ocean heights")
        archive.write(atlas, "ocean_tides.zip")
    with ZipFile(atlas) as ocean:
        ocean.extractall(tmp_path)
    site = eot20_harmonics(tmp_path / "ocean_tides", **STATION)
    assert site == eot20_harmonics(source, **STATION, mass_policy="native")

    otl.main([str(source), str(output), *ARGS])
    table = read_blq(output)
    restored = table.gravity_harmonics("Test")

    assert table.model == site.model
    assert table.comments.count("Water mass policy: native") == 1
    assert restored.mass_policy == "native"
    assert "Water density 1027 kg/m^3" in table.comments
    assert restored.height_above_sea_m == 250
    assert "SSA" not in restored.constituents
    assert table.stations[0].phases_deg[0][-1] == 720
    assert all(f"SHA256 {n} {h}" in table.comments for n, h in site.source_sha256)
    by_wave = dict(zip(restored.constituents, restored.coefficients_uGal, strict=True))
    np.testing.assert_allclose(
        [by_wave[w] for w in WAVES], site.coefficients_uGal, atol=1e-14, rtol=0
    )


@pytest.mark.parametrize("policy", ["native", "wet"])
def test_cli_diagnostics_preserve_the_blq_file(atlas, tmp_path, policy):
    plain = tmp_path / "plain.blq"
    detailed = tmp_path / "detailed.blq"
    report = tmp_path / "terms.csv"
    args = [*ARGS, "--mass-policy", policy, "--spherical-harmonics", "3"]

    otl.main([str(atlas), str(plain), *args])
    otl.main([str(atlas), str(detailed), *args, "--diagnostics", str(report)])
    restored = read_blq(detailed).gravity_harmonics()
    with report.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    assert detailed.read_bytes() == plain.read_bytes()
    assert restored.diagnostics == ()
    assert tuple(row["constituent"] for row in rows) == WAVES
    by_wave = dict(zip(restored.constituents, restored.coefficients_uGal, strict=True))
    for row in rows:
        assert row["point"] == restored.point
        assert row["model"] == restored.model
        assert row["method"] == restored.method
        assert row["mass_policy"] == policy
        assert row["max_extrapolation_km"] == ""
        assert "10.17882/79489" in row["attribution"]
        for part in ("real", "imag"):
            gravity = float(row[f"gravity_uGal_{part}"])
            terms = (
                float(row[f"surface_attraction_uGal_{part}"])
                + float(row[f"elastic_uGal_{part}"])
                + float(row[f"height_increment_uGal_{part}"])
                - float(row[f"removed_inner_height_uGal_{part}"])
                + float(row[f"local_attraction_uGal_{part}"])
            )
            assert terms == pytest.approx(gravity, abs=1e-14)
            expected = getattr(by_wave[row["constituent"]], part)
            assert gravity == pytest.approx(expected, abs=1e-14)


def test_late_blq_collision_preserves_the_existing_file(atlas, tmp_path, monkeypatch):
    output = tmp_path / "site.blq"
    report = tmp_path / "terms.csv"
    write = otl.write_blq

    def collision(path, table):
        path.write_text("existing")
        write(path, table)

    monkeypatch.setattr(otl, "write_blq", collision)
    with pytest.raises(SystemExit) as exc:
        otl.main([str(atlas), str(output), *ARGS, "--diagnostics", str(report)])

    assert exc.value.code == 2
    assert output.read_text() == "existing"
    assert not report.exists()


def test_cli_write_failure_removes_both_new_outputs(atlas, tmp_path, monkeypatch):
    output = tmp_path / "site.blq"
    report = tmp_path / "terms.csv"
    original_open = Path.open

    @contextmanager
    def failed_flush(stream):
        with stream:
            yield stream
        raise OSError("Cannot flush station file")

    def open_file(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        return failed_flush(stream) if path == output else stream

    monkeypatch.setattr(Path, "open", open_file)
    with pytest.raises(SystemExit) as exc:
        otl.main([str(atlas), str(output), *ARGS, "--diagnostics", str(report)])

    assert exc.value.code == 2
    assert not output.exists()
    assert not report.exists()


@pytest.mark.parametrize("degree", [0, 3])
def test_finite_degree_blq_uses_both_greenwich_half_cells(atlas, tmp_path, degree):
    # At the antipode P_n(-1) = (-1)^n and the water is directly below
    # the station at distance 2R + h. Only its direct attraction changes.
    response = gravity_response(degree)
    n = response.degree
    multiplier = np.sum((-1.0) ** n * (2 * n + 1) * response.total.magnitude)
    multiplier += response.direct[0].magnitude * (2 / (2 + 250 / 6_371_000) ** 2 - 0.5)
    area = np.sin(np.pi / 8) / 8
    expected = area * multiplier * (3 - 4j) * np.arange(1, 11)
    output = tmp_path / "finite.blq"

    otl.main([str(atlas), str(output), *ARGS, "--spherical-harmonics", str(degree)])
    table = read_blq(output)
    site = table.gravity_harmonics("Test")

    assert table.model == "EOT20 v1.0.0"
    assert any(
        f"Spherical harmonics through degree and order {degree}" in c
        for c in table.comments
    )
    assert f"degree and order {degree}" in site.method
    assert sum(c.startswith("SHA256 ") for c in table.comments) == 12
    by_wave = dict(zip(site.constituents, site.coefficients_uGal, strict=True))
    np.testing.assert_allclose(
        [by_wave[w] for w in WAVES], expected, atol=1e-14, rtol=0
    )


@pytest.mark.parametrize(
    ("degree", "message"),
    [("-1", "nonnegative"), ("4", "exceeds 3"), ("2.5", "invalid int")],
)
def test_invalid_degree_leaves_no_blq(atlas, tmp_path, capsys, degree, message):
    output = tmp_path / "invalid.blq"

    with pytest.raises(SystemExit) as exc:
        otl.main([str(atlas), str(output), *ARGS, "--spherical-harmonics", degree])

    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("point", "", "station name"),
        ("point", "A\nB", "station name"),
        ("point", "A, West", "station name"),
        ("point", "A LON/LAT: X", "station name"),
        ("point", "$$ A", "station name"),
        ("latitude_deg", -66.01, "66°"),
        ("longitude_deg", 181, "bounds"),
        ("height_above_sea_m", -1, "nonnegative"),
        ("recorded_elevation_m", np.nan, "finite"),
    ],
)
def test_reject_geometry_before_reading(key, value, error):
    with pytest.raises(ValueError, match=error):
        eot20_harmonics("absent.zip", **{**STATION, key: value})


@pytest.mark.parametrize("policy", ["global", "unspecified", None, True, ["wet"]])
def test_reject_unknown_mass_policy_before_reading(policy):
    with pytest.raises(ValueError, match="mass_policy"):
        eot20_harmonics("absent.zip", **STATION, mass_policy=policy)


@pytest.mark.parametrize("policy", ["native", "wet"])
def test_coastal_station_has_no_output(atlas, tmp_path, capsys, policy):
    output = tmp_path / "coastal.blq"
    args = [*ARGS, "--mass-policy", policy]
    args[args.index("--lon") + 1] = "0"

    with pytest.raises(SystemExit) as exc:
        otl.main([str(atlas), str(output), *args])

    assert exc.value.code == 2
    assert "Q1 water within 90 km" in capsys.readouterr().err
    assert not output.exists()


def test_reject_non_boolean_diagnostics_before_reading():
    with pytest.raises(TypeError, match="diagnostics"):
        eot20_harmonics("absent.zip", **STATION, diagnostics="wet")


def test_reject_missing_and_duplicate_members(tmp_path):
    source = tmp_path / "EOT20.zip"
    with ZipFile(source, "w") as archive:
        archive.writestr("load_tides.zip", b"")

    with pytest.raises(ValueError, match="exactly one ocean_tides/Q1"):
        eot20_harmonics(source, **STATION)
    with pytest.raises(FileNotFoundError, match=r"Q1_ocean_eot20\.nc"):
        eot20_harmonics(tmp_path, **STATION)

    with ZipFile(source, "a") as archive:
        archive.writestr("ocean_tides.zip", b"")
        with pytest.warns(UserWarning, match="Duplicate"):
            archive.writestr("ocean_tides.zip", b"")

    with pytest.raises(ValueError, match=r"Duplicate ocean_tides\.zip"):
        eot20_harmonics(source, **STATION)


def test_reject_non_native_resolution():
    with pytest.raises(ValueError, match="lat grid"):
        eot20_harmonics(OCEAN, **STATION)


@pytest.mark.parametrize(
    ("field", "attribute", "value", "error"),
    [
        (None, "title", "EOT20, load tide component", "ocean tide heights"),
        (None, "product_version", 2, "ocean tide heights"),
        ("lon", "units", "degrees_west", "lon grid"),
        ("real", "units", "m", "Q1 real field"),
        ("imag", "scale_factor", 1.5, "Q1 imag field"),
        ("amplitude", "_FillValue", -9999, "Q1 amplitude field"),
        (
            "phase",
            "long_name",
            "Ocean tide phase component at S2 frequency",
            "Q1 phase field",
        ),
    ],
)
def test_reject_incompatible_grid_metadata(atlas, field, attribute, value, error):
    with ZipFile(atlas) as archive:
        raw = archive.read("ocean_tides/Q1_ocean_eot20.nc")

    with pyfive.File(BytesIO(raw)) as grid:
        target = grid if field is None else grid[field]
        target.attrs[attribute] = value

        with pytest.raises(ValueError, match=error):
            _eot20._fields(grid, "Q1")


@pytest.mark.parametrize(
    ("height", "lag", "error"),
    [
        (0, 0, "Empty"),
        (np.nan, 0, "Non-finite"),
        (1j, 90, "Greenwich lag"),
        (-1j, 90, "MF water within 90 km"),
    ],
)
def test_check_each_wave_on_its_own_support(monkeypatch, height, lag, error):
    fields = [
        np.array([[v]]) for v in (np.real(height), -np.imag(height), abs(height), lag)
    ]
    monkeypatch.setattr(_eot20, "_fields", lambda *_: fields)
    monkeypatch.setattr(_eot20, "_LAT", np.array([0.0]))

    with pytest.raises(ValueError, match=error):
        _eot20._integrate(
            None, "MF", HeightIntegral(np.zeros((1, 1))), np.ones((1, 1), dtype=bool)
        )


def test_truncated_grid_has_filename_in_diagnostic(atlas, tmp_path, capsys):
    with ZipFile(atlas) as archive:
        archive.extractall(tmp_path)
    folder = tmp_path / "ocean_tides"
    (folder / "Q1_ocean_eot20.nc").write_bytes(b"\x89HDF\r\n\x1a\n")
    output = tmp_path / "bad.blq"

    with pytest.raises(SystemExit) as exc:
        otl.main([str(folder), str(output), *ARGS])

    assert exc.value.code == 2
    assert "Q1_ocean_eot20.nc" in capsys.readouterr().err
    assert not output.exists()
