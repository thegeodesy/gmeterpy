"""Offline FES2022b station integration, attribution and BLQ prediction."""

import lzma
import re
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyfive
import pytest
import shapely
from thegeodesy.referencing import Epoch

from gmeterpy.cli import otl
from gmeterpy.io import BLQTable, read_blq
from gmeterpy.models.ocean_loading import (
    _coastline,
    _convolution,
    _fes2022b,
    fes2022b_harmonics,
    ocean_loading,
)
from gmeterpy.models.ocean_loading._atlas import HeightIntegral, integrate_heights

WAVES = ("Q1", "O1", "P1", "K1", "N2", "M2", "S2", "K2", "MM", "MF", "SSA")
STATION = dict(point="Test", latitude_deg=0, longitude_deg=180, height_above_sea_m=250)
ARGS = [
    "--model",
    "FES2022b",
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
def atlas(tmp_path, monkeypatch):
    folder = tmp_path / "ocean_tide_20241025"
    folder.mkdir()
    digests = {}
    with ZipFile(Path(__file__).parent / "data" / "fes2022b.zip") as archive:
        for wave in WAVES:
            name = f"{wave.lower()}_fes2022.nc"
            raw = archive.read(name)
            digests[wave] = sha256(raw).hexdigest()
            (folder / name).write_bytes(raw)

    monkeypatch.setattr(_fes2022b, "_SHA256", digests)
    monkeypatch.setattr(_fes2022b, "_LAT", np.linspace(-90, 90, 5))
    monkeypatch.setattr(_fes2022b, "_LON", np.linspace(0, 360, 9))
    return folder


def _compress(path):
    compressed = path.with_suffix(".nc.xz")
    compressed.write_bytes(lzma.compress(path.read_bytes(), preset=0))
    path.unlink()
    return compressed


def test_signed_lags_and_antipodal_half_cells(atlas):
    # A lag of -90° gives a positive imaginary height. For Ssa the two
    # half cells have opposite representations of the same 180° lag.
    area = np.sin(np.pi / 8) / 8
    heights = np.r_[10j * np.arange(1, 11), -110]
    expected = heights * _convolution.gravity_weights(np.array([2.0]), area, 250)

    site = fes2022b_harmonics(atlas, **STATION, recorded_elevation_m=252)
    for path in atlas.glob("*.nc"):
        _compress(path)
    packed = fes2022b_harmonics(atlas, **STATION, recorded_elevation_m=252)

    assert packed == site
    assert site.model == "FES2022b"
    assert site.mass_policy == "native"
    assert site.recorded_elevation_m == 252
    assert site.constituents == WAVES
    np.testing.assert_allclose(site.coefficients_uGal, expected, atol=1e-14, rtol=0)
    assert len(site.source_sha256) == 13
    for wave, digest in _fes2022b._SHA256.items():
        assert dict(site.source_sha256)[f"{wave.lower()}_fes2022.nc"] == digest


def test_wet_mean_uses_signed_phases_and_the_fill_mask(atlas):
    area = np.sin(np.pi / 8) / 8
    west = _convolution.gravity_weights(2.0, area, 250)
    east = _convolution.gravity_weights(np.sqrt(2), area, 250)
    expected = np.r_[5j * np.arange(1, 11), -55] * (west - east)

    site = fes2022b_harmonics(atlas, **STATION, mass_policy="wet", diagnostics=True)

    assert site.mass_policy == "wet"
    np.testing.assert_allclose(site.coefficients_uGal, expected, atol=1e-14, rtol=0)
    means = np.r_[5j * np.arange(1, 11), -55]
    for row, mean in zip(site.diagnostics, means, strict=True):
        assert row.wet_fraction == pytest.approx(2 * area)
        assert row.wet_mean_cm == pytest.approx(mean)
        assert row.applied_mean_cm == row.wet_mean_cm
        assert abs(row.mass_residual_cm) < 1e-14


@pytest.mark.parametrize("degree", [None, 3])
@pytest.mark.parametrize("policy", ["native", "wet"])
def test_cli_mixed_files_preserve_source_and_prediction(
    atlas, tmp_path, degree, policy
):
    _compress(atlas / "m2_fes2022.nc")
    (atlas / "sa_fes2022.nc").write_bytes(b"outside BLQ")
    output = tmp_path / "site.blq"
    direct = fes2022b_harmonics(
        atlas, **STATION, spherical_harmonic_degree=degree, mass_policy=policy
    )
    extra = [] if degree is None else ["--spherical-harmonics", str(degree)]

    otl.main([*ARGS, str(atlas), str(output), "--mass-policy", policy, *extra])
    table = read_blq(output)
    restored = table.gravity_harmonics("Test")

    assert set(restored.constituents) == set(WAVES)
    assert table.model == "FES2022b"
    assert restored.mass_policy == policy
    assert table.comments.count(f"Water mass policy: {policy}") == 1
    assert restored.method == direct.method
    assert table.comments.count(f"Integration method: {direct.method}") == 1
    assert ("Spherical harmonics" in direct.method) == (degree is not None)
    assert "Generated using AVISO+ Products" in output.read_text()
    assert "10.24400/527896/A01-2024.004" in output.read_text()
    assert "License_Aviso.pdf" in output.read_text()
    assert "RE14" not in output.read_text()
    assert all(f"SHA256 {n} {h}" in table.comments for n, h in direct.source_sha256)
    assert restored.attribution == direct.attribution
    assert set(BLQTable.from_gravity(direct).comments) <= set(table.comments)

    epochs = Epoch.from_iso(["2013-07-01", "2020-01-01"], scale="utc")
    correction = ocean_loading(epochs, restored)
    assert correction.metadata["mass_policy"] == policy
    assert correction.metadata["attribution"] == direct.attribution
    np.testing.assert_allclose(
        correction.quantity.magnitude,
        ocean_loading(epochs, direct).quantity.magnitude,
        atol=1e-13,
        rtol=0,
    )


@pytest.mark.parametrize("policy", ["native", "wet"])
def test_supported_zero_requires_coastline(atlas, policy):
    with pytest.raises(ValueError, match="water near the station"):
        fes2022b_harmonics(atlas, **dict(STATION, longitude_deg=90), mass_policy=policy)


@pytest.mark.parametrize(
    ("field", "key", "value", "error"),
    [
        (None, "title", "FES2022 load tides", "ocean elevations"),
        (None, "product_version", "a", "ocean elevations"),
        ("lon", "units", "degrees_west", "lon grid"),
        ("amplitude", "units", "m", "Q1 field"),
        ("phase", "long_name", "Greenwich lag at K1 frequency", "Q1 field"),
        ("phase", "scale_factor", 0.1, "Q1 field"),
        ("phase", "_FillValue", 0, "Q1 field"),
    ],
)
def test_reject_incompatible_metadata(atlas, field, key, value, error):
    with pyfive.File(str(atlas / "q1_fes2022.nc")) as grid:
        target = grid if field is None else grid[field]
        target.attrs[key] = value

        with pytest.raises(ValueError, match=error):
            _fes2022b._integrate(
                grid, "Q1", HeightIntegral(np.ones((5, 9))), None, None
            )


@pytest.mark.parametrize("mode", ["height", "full"])
def test_regional_signed_phase_and_local_replacement(
    atlas, monkeypatch, tmp_path, mode
):
    def island(*args):
        return lambda lon, lat: np.abs(lon) < 0.1, _coastline._GSHHG

    monkeypatch.setattr(_coastline, "regional_land", island)
    site = dict(STATION, longitude_deg=0.099, height_above_sea_m=25, coastline="island")
    survey = tmp_path / "land.geojson"
    survey.write_text(shapely.to_geojson(shapely.box(0, -0.1, 0.0992, 0.1)))
    gauge = tmp_path / "gauge.csv"
    gauge.write_text("constituent,amplitude_m,greenwich_lag_deg\nM2,0.8,90\n")

    regional = fes2022b_harmonics(atlas, **site)
    local = fes2022b_harmonics(
        atlas,
        **site,
        local_integration=mode,
        local_shoreline=survey,
        tide_gauge=gauge,
        local_radius_m=2000,
        diagnostics=True,
    )

    assert regional.max_extrapolation_km == local.max_extrapolation_km
    assert regional.max_extrapolation_km > 0
    assert regional.coefficients_uGal[5].imag > 0
    changed = [
        wave
        for wave, before, after in zip(
            WAVES, regional.coefficients_uGal, local.coefficients_uGal, strict=True
        )
        if before != after
    ]
    if mode == "height":
        assert changed == ["M2"]
    else:
        assert tuple(changed) == WAVES
        assert local.diagnostics[5].local_height_increment_uGal.imag < 0
        assert local.diagnostics[-2].local_height_increment_uGal.imag > 0
        assert local.diagnostics[-1].local_source == "atlas"
        ssa = local.diagnostics[-1].local_height_increment_uGal
        assert ssa.real < 0
        assert ssa.imag == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("duplicate", [True, False])
def test_require_unique_files_before_computing_weights(atlas, monkeypatch, duplicate):
    def reject(*args, **kwargs):
        pytest.fail("Computed weights for an incomplete or ambiguous atlas")

    monkeypatch.setattr(_convolution, "station_weights", reject)
    path = atlas / "ssa_fes2022.nc"
    if duplicate:
        path.with_suffix(".nc.xz").write_bytes(b"duplicate")
    else:
        path.unlink()

    with pytest.raises(ValueError, match=r"exactly one.*ssa_fes2022"):
        fes2022b_harmonics(atlas, **STATION)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("swapped", "SHA-256 mismatch.*q1_fes2022.nc"),
        ("truncated", "Cannot decompress.*q1_fes2022.nc.xz"),
        ("oversize", "Unexpected size.*q1_fes2022.nc.xz"),
        ("long-period", "--long-period is unavailable"),
        ("file", "ocean_tide_20241025 directory"),
    ],
)
def test_reject_incompatible_inputs_without_blq(
    atlas, tmp_path, monkeypatch, capsys, fault, message
):
    output = tmp_path / "site.blq"
    path = atlas / "q1_fes2022.nc"
    extra = []
    if fault == "swapped":
        path.write_bytes((atlas / "o1_fes2022.nc").read_bytes())
    elif fault == "truncated":
        packed = _compress(path)
        packed.write_bytes(packed.read_bytes()[:-8])
    elif fault == "oversize":
        _compress(path)
        monkeypatch.setattr(_fes2022b, "_MAX_BYTES", 1024)
    elif fault == "long-period":
        extra = ["--long-period", "re14.tar"]
    elif fault == "file":
        atlas = path

    with pytest.raises(SystemExit) as exc:
        otl.main([*ARGS, str(atlas), str(output), *extra])

    assert exc.value.code == 2
    assert re.search(message, capsys.readouterr().err)
    assert not output.exists()


@pytest.mark.parametrize(
    ("lag", "limits"), [(-181, (-180, 180)), (181, (-180, 180)), (-1, (0, 360))]
)
def test_keep_distinct_lag_conventions(lag, limits):
    amplitude = np.array([[1, 999]])
    phase = np.array([[lag, 999]])

    with pytest.raises(ValueError, match="Greenwich lag"):
        integrate_heights(
            amplitude,
            phase,
            999,
            "M2",
            HeightIntegral(np.ones_like(amplitude)),
            None,
            None,
            lag_range=limits,
        )
