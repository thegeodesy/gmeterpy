"""Native ocean heights, optional long-period waves and BLQ export."""

from dataclasses import replace
from gzip import compress
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pooch
import pytest
import shapely
from thegeodesy.referencing import Epoch

from gmeterpy.cli import otl
from gmeterpy.io import read_blq, resources
from gmeterpy.models.ocean_loading import (
    _coastline,
    _dtu23,
    _got55,
    dtu23_harmonics,
    got55_harmonics,
    ocean_loading,
)
from gmeterpy.models.ocean_loading._atlas import HeightIntegral, integrate_heights
from gmeterpy.models.ocean_loading._convolution import _area, gravity_weights

EXAMPLES = Path(__file__).parent / "data"
PRINCIPAL = ("Q1", "O1", "P1", "K1", "N2", "M2", "S2", "K2")
LONG_PERIOD = ("MM", "MF", "SSA")
SITE = dict(point="Test", latitude_deg=0, longitude_deg=180, height_above_sea_m=250)
ARGS = ["--station", "Test", "--lat", "0", "--lon", "180", "--height", "250"]


def _ascii(wave, index):
    """Two Greenwich half cells give the same net load as the GOT fixture."""
    a = np.full((5, 9), 999.0)
    lag = a.copy()
    a[2, [0, 2, -1]] = [6 * index, 0, 14 * index]
    lag[2, [0, 2, -1]] = [90, 360, 90]

    lines = []
    for label, values in (("Amplitude (cm)", a), ("Phase (degrees)", lag)):
        lines.extend(
            [
                f"{wave} DTU23 ocean tide constituent",
                label,
                "5 9",
                "-90 90",
                "0 360",
                "999 999",
                "(11f7.2)",
            ]
        )
        lines.extend("".join(f"{v:7.2f}" for v in row) for row in values)
    return ("\n".join(lines) + "\n").encode()


@pytest.fixture
def archives(monkeypatch, tmp_path):
    def reject(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(pooch.HTTPDownloader, "__call__", reject)
    monkeypatch.setattr(_got55, "_GOT_LAT", np.linspace(-90, 90, 5))
    monkeypatch.setattr(_got55, "_GOT_LON", np.arange(8) * 45.0)
    monkeypatch.setattr(_got55, "_RE14_LAT", np.linspace(-90, 90, 7))
    monkeypatch.setattr(_got55, "_RE14_LON", np.arange(1, 13) * 30.0)
    monkeypatch.setattr(_dtu23, "_LAT", np.linspace(-90, 90, 5))
    monkeypatch.setattr(_dtu23, "_LON", np.linspace(0, 360, 9))

    dtu = tmp_path / "DTU23.zip"
    with ZipFile(dtu, "w") as atlas:
        for index, wave in enumerate(PRINCIPAL, start=1):
            atlas.writestr(f"DTU23/{wave}_DTU23.d.gz", compress(_ascii(wave, index)))
        atlas.writestr("DTU23/M4_DTU23.d.gz", b"outside BLQ")

    files = {
        "got5.5": EXAMPLES / "got5.5.tar.gz",
        "re14": EXAMPLES / "re14.tar",
        "dtu23": dtu,
    }
    registry = dict(resources.DATASETS)
    for name, path in files.items():
        registry[name] = replace(
            registry[name],
            file=replace(
                registry[name].file,
                sha256=sha256(path.read_bytes()).hexdigest(),
                size=path.stat().st_size,
            ),
        )
    monkeypatch.setattr(resources, "DATASETS", registry)
    return files


@pytest.mark.parametrize("n,first", [(8, 0), (6, 1)])
def test_periodic_grid_has_full_cells_at_both_edges(n, first):
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 180 * n + 1)
    longitude = np.deg2rad((np.arange(360 * n) + first) / n)

    cells = _area(latitude, longitude)

    assert cells.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_array_equal(cells[:, 0], cells[:, 1])
    np.testing.assert_array_equal(cells[:, -1], cells[:, 1])


@pytest.mark.parametrize(
    ("name", "calculate"), [("got5.5", got55_harmonics), ("dtu23", dtu23_harmonics)]
)
def test_each_grid_uses_its_native_antipodal_area(archives, name, calculate):
    # A 90° lag at the antipode gives a purely negative imaginary effect.
    # The long-period cells are 30° wide, the short-period cells 45°.
    widths = np.deg2rad([45] * 8 + [30] * 3)
    areas = np.sin(widths / 2) * widths / (2 * np.pi)
    expected = -10j * np.arange(1, 12) * gravity_weights(np.full(11, 2.0), areas, 250)

    native = calculate(archives[name], **SITE)
    combined = calculate(archives[name], long_period=archives["re14"], **SITE)

    assert native.constituents == PRINCIPAL
    assert combined.constituents == PRINCIPAL + LONG_PERIOD
    assert native.coefficients_uGal == combined.coefficients_uGal[:8]
    assert combined.model == f"{native.model} + RE14"
    np.testing.assert_allclose(combined.coefficients_uGal, expected, rtol=0, atol=1e-14)
    assert len(combined.source_sha256) == 13
    assert all(
        f"{w.title()}_RE14_oceantide.nc" in dict(combined.source_sha256)
        for w in LONG_PERIOD
    )


@pytest.mark.parametrize(
    ("name", "calculate"), [("got5.5", got55_harmonics), ("dtu23", dtu23_harmonics)]
)
def test_wet_mean_includes_supported_zeros_on_both_grids(archives, name, calculate):
    # Equal wet areas at Greenwich and 90° E carry -10i and 0 cm for
    # the first wave. Removing the mean leaves -5i and +5i cm.
    widths = np.deg2rad([45] * 8 + [30] * 3)
    areas = np.sin(widths / 2) * widths / (2 * np.pi)
    west = gravity_weights(2.0, areas, 250)
    east = gravity_weights(np.sqrt(2), areas, 250)
    expected = -5j * np.arange(1, 12) * (west - east)

    site = calculate(
        archives[name],
        **SITE,
        long_period=archives["re14"],
        mass_policy="wet",
        diagnostics=True,
    )

    assert site.mass_policy == "wet"
    np.testing.assert_allclose(site.coefficients_uGal, expected, rtol=0, atol=1e-14)
    for i, (row, wave) in enumerate(
        zip(site.diagnostics, site.constituents, strict=True)
    ):
        assert row.constituent == wave
        assert row.wet_fraction == pytest.approx(2 * areas[i])
        assert row.wet_mean_cm == pytest.approx(-5j * (i + 1))
        assert abs(row.mass_residual_cm) < 1e-14
        assert row.gravity_uGal == pytest.approx(expected[i], abs=1e-14)


@pytest.mark.parametrize("name", ["got5.5", "dtu23"])
@pytest.mark.parametrize("include_long_period", [False, True])
@pytest.mark.parametrize("degree", [None, 3])
def test_cli_exports_only_supplied_waves(
    archives, name, include_long_period, degree, tmp_path
):
    output = tmp_path / "Test.blq"
    extra = ["--long-period", str(archives["re14"])] if include_long_period else []
    if degree is not None:
        extra += ["--spherical-harmonics", str(degree)]
    calculate = got55_harmonics if name == "got5.5" else dtu23_harmonics
    site = calculate(
        archives[name],
        **SITE,
        long_period=archives["re14"] if include_long_period else None,
        spherical_harmonic_degree=degree,
    )

    otl.main(["--model", name.upper(), str(archives[name]), str(output), *ARGS, *extra])
    table = read_blq(output)
    restored = table.gravity_harmonics("Test")

    assert table.model == site.model
    assert f"Integration method: {site.method}" in table.comments
    assert ("Spherical harmonics" in site.method) == (degree is not None)
    assert set(restored.constituents) == set(site.constituents)
    assert any("RE14" in c for c in table.comments) == include_long_period
    assert any("CC BY-NC 4.0" in c for c in table.comments) == (name == "dtu23")
    assert all(f"SHA256 {n} {h}" in table.comments for n, h in site.source_sha256)

    epochs = Epoch.from_iso(["2013-07-01", "2020-01-01"], scale="utc")
    np.testing.assert_allclose(
        ocean_loading(epochs, restored).quantity.magnitude,
        ocean_loading(epochs, site).quantity.magnitude,
        atol=1e-13,
        rtol=0,
    )


@pytest.mark.parametrize("name", ["got5.5", "dtu23"])
def test_zero_amplitude_still_marks_coastal_water(archives, name):
    site = {**SITE, "longitude_deg": 90}
    calculate = got55_harmonics if name == "got5.5" else dtu23_harmonics

    with pytest.raises(ValueError, match="water near the station"):
        calculate(archives[name], **site)


@pytest.mark.parametrize(
    ("amplitude", "phase", "error"),
    [
        (999, 0, "mask"),
        (0, 999, "mask"),
        (-1, 0, "amplitude"),
        (1, np.nan, "lag"),
        (np.inf, 90, "amplitude"),
        (1, 361, "lag"),
    ],
)
def test_invalid_heights(amplitude, phase, error):
    amp = np.array([[amplitude, 999]])
    lag = np.array([[phase, 999]])

    with pytest.raises(ValueError, match=error):
        integrate_heights(
            amp, lag, 999, "MF", HeightIntegral(np.ones_like(amp)), None, None
        )


def test_dtu23_validates_the_phase_header_and_row_count(archives):
    raw = _ascii("M2", 1)
    integral = HeightIntegral(np.ones((5, 9)))

    with pytest.raises(ValueError, match="Phase header"):
        _dtu23._integrate(
            BytesIO(raw.replace(b"degrees", b"radians")), "M2", integral, None, None
        )
    with pytest.raises(ValueError, match="Incomplete"):
        _dtu23._integrate(BytesIO(raw[:-78]), "M2", integral, None, None)


def test_dtu23_line_wrap_and_latitude_strip_boundary(monkeypatch):
    monkeypatch.setattr(_dtu23, "_LAT", np.linspace(-90, 90, 97))
    monkeypatch.setattr(_dtu23, "_LON", np.linspace(0, 360, 13))
    expected = np.arange(97 * 13).reshape(97, 13) / 100
    lines = [
        "P1 DTU23 ocean tide constituent",
        " Amplitude   (cm)",
        "97 13",
        "-90 90",
        "0 360",
        "999 999",
        "(11f7.2)",
    ]
    for row in expected:
        lines.append("".join(f"{v:7.2f}" for v in row[:11]))
        lines.append("".join(f"{v:7.2f}" for v in row[11:]))
    stream = BytesIO(("\n".join(lines) + "\nP1 phase header").encode())

    result = _dtu23._field(stream, "P1", b"Amplitude", b"(cm)")

    np.testing.assert_array_equal(result, expected)
    assert stream.read() == b"P1 phase header"


def test_check_long_period_archive_before_decoding_primary(archives, monkeypatch):
    def unexpected(*args):
        pytest.fail("Decoded a primary grid before checking RE14")

    monkeypatch.setattr(_dtu23, "_integrate", unexpected)

    with pytest.raises(ValueError, match="re14: expected a regular file"):
        dtu23_harmonics(archives["dtu23"], long_period=archives["got5.5"], **SITE)


@pytest.mark.parametrize(
    ("name", "calculate"), [("got5.5", got55_harmonics), ("dtu23", dtu23_harmonics)]
)
@pytest.mark.parametrize("mode", ["height", "full"])
def test_shoreline_and_gauge_with_re14(
    archives, name, calculate, mode, monkeypatch, tmp_path
):
    def island(*args):
        return lambda lon, lat: np.abs(lon) < 0.1, _coastline._GSHHG

    monkeypatch.setattr(_coastline, "regional_land", island)
    site = dict(
        SITE,
        longitude_deg=0.099,
        height_above_sea_m=25,
        coastline="island",
        long_period=archives["re14"],
    )
    survey = tmp_path / "land.geojson"
    survey.write_text(shapely.to_geojson(shapely.box(0, -0.1, 0.0992, 0.1)))
    gauge = tmp_path / "gauge.csv"
    gauge.write_text("constituent,amplitude_m,greenwich_lag_deg\nM2,0.8,90\n")

    regional = calculate(archives[name], **site)
    local = calculate(
        archives[name],
        **site,
        local_integration=mode,
        local_shoreline=survey,
        tide_gauge=gauge,
        local_radius_m=2000,
        diagnostics=True,
    )

    assert regional.max_extrapolation_km == local.max_extrapolation_km
    assert regional.max_extrapolation_km > 0
    changed = [
        wave
        for wave, before, after in zip(
            local.constituents,
            regional.coefficients_uGal,
            local.coefficients_uGal,
            strict=True,
        )
        if before != after
    ]
    if mode == "height":
        assert changed == ["M2"]
    else:
        assert tuple(changed) == local.constituents
        for row in local.diagnostics:
            assert row.local_source == ("gauge" if row.constituent == "M2" else "atlas")
        np.testing.assert_allclose(
            [row.gravity_uGal for row in local.diagnostics],
            local.coefficients_uGal,
            atol=1e-11,
        )
    assert local.constituents[-3:] == LONG_PERIOD
    assert len(dict(local.source_sha256)) == 16


def test_reject_wrong_release_and_incompatible_long_period_input(
    archives, tmp_path, capsys
):
    output = tmp_path / "Test.blq"
    for model, file, message in (
        ("got5.5", "dtu23", "got5.5: expected a regular file"),
        ("dtu23", "got5.5", "dtu23: expected a regular file"),
        ("eot20", "got5.5", "--long-period is unavailable"),
    ):
        with pytest.raises(SystemExit) as exc:
            otl.main(
                [
                    "--model",
                    model,
                    str(archives[file]),
                    str(output),
                    "--long-period",
                    str(archives["re14"]),
                    *ARGS,
                ]
            )

        assert exc.value.code == 2
        assert message in capsys.readouterr().err
        assert not output.exists()
