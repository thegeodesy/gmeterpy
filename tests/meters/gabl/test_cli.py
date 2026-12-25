"""Validate GABL correction settings before fitting or writing reports."""

from pathlib import Path

import pandas as pd
import pytest

from gmeterpy.cli import gabl
from gmeterpy.io import BLQStation, BLQTable, write_blq
from gmeterpy.meters.gabl.core import GABLProject


def test_project_settings_and_command_line_precedence(tmp_path):
    config_dir = tmp_path / "settings"
    config_dir.mkdir()
    path = config_dir / "gabl.ini"
    path.write_text(
        "[ProjectParams]\n"
        "tide = ocean.dat\n"
        "tide_model = pygtide\n"
        "polar-model = iers\n"
        "plot_residuals = false\n"
        "ellipsoidal_height = 280\n"
        "elev = 250\n"
        "tide_iers = rapid\n"
        "polar_iers = predicted\n"
        "timezone = 3.5\n"
    )
    (config_dir / "ocean.dat").touch()

    _, args = gabl._parse_args(
        [str(tmp_path), "-c", str(path), "--tide-iers", "final", "--elev", "251"]
    )

    assert args.tide == config_dir / "ocean.dat"
    assert args.tide_model == "pygtide"
    assert args.polar_model == "iers"
    assert args.tide_iers == "final"
    assert args.polar_iers == "predicted"
    assert args.ellipsoidal_height == 280
    assert args.elev == 251
    assert args.timezone == 3.5
    assert args.plot_residuals is False


def test_blq_settings_are_relative_to_the_ini_file(tmp_path):
    folder = tmp_path / "settings"
    folder.mkdir()
    (folder / "sites.blq").touch()
    path = folder / "gabl.ini"
    path.write_text(
        "[ProjectParams]\n"
        "tide_model = pygtide\n"
        "ellipsoidal_height = 280\n"
        "ocean-blq = sites.blq\n"
        "ocean_station = A\n"
        "ocean_height = 249.7\n"
        "ocean-recorded-elevation = 250\n"
        "ocean_iers = rapid\n"
        "ocean_admittance = short\n"
    )

    _, args = gabl._parse_args(
        [
            str(tmp_path),
            "-c",
            str(path),
            "--ocean-station",
            "B",
            "--ocean-iers",
            "final",
        ]
    )

    assert args.ocean_blq == folder / "sites.blq"
    assert args.ocean_station == "B"
    assert args.ocean_height == 249.7
    assert args.ocean_recorded_elevation == 250
    assert args.ocean_iers == "final"
    assert args.ocean_admittance == "short"
    assert args.elev is None

    _, override = gabl._parse_args(
        [str(tmp_path), "-c", str(path), "--ocean-admittance", "full"]
    )
    assert override.ocean_admittance == "full"

    _, automatic = gabl._parse_args(
        [str(tmp_path), "-c", str(path), "--ocean-admittance", "auto"]
    )
    assert automatic.ocean_admittance == "auto"


def test_prolet_loading_setting_and_cli_override(tmp_path):
    (tmp_path / "tide.dat").touch()
    config = tmp_path / "project.ini"
    config.write_text("[ProjectParams]\ntide = tide.dat\nprolet_ocean = embedded\n")
    base = [str(tmp_path), "-c", str(config)]

    _, settings = gabl._parse_args(base)
    _, override = gabl._parse_args([*base, "--prolet-ocean", "replay"])

    assert settings.prolet_ocean == "embedded"
    assert override.prolet_ocean == "replay"


@pytest.mark.parametrize("key", ["polar_model", "ocean_admittance", "prolet_ocean"])
def test_unknown_ini_model_is_not_a_fallback(tmp_path, capsys, key):
    path = tmp_path / "gabl.ini"
    path.write_text(f"[ProjectParams]\n{key} = bogus\n")

    with pytest.raises(SystemExit) as error:
        gabl.main([str(tmp_path), "-c", str(path)])

    assert error.value.code == 2
    assert key in capsys.readouterr().err


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ([], "--tide FILE"),
        (["--tide-model", "pygtide", "--elev", "230"], "--ellipsoidal-height"),
        (["--tide", "tide.dat", "--polar-model", "iers"], "--ellipsoidal-height"),
        (["--tide-model", "pygtide", "--ellipsoidal-height", "nan"], "finite"),
        (["--tide-model", "pygtide", "--ellipsoidal-height", "6000"], "5000"),
        (["--tide", "tide.dat", "--tide-iers", "rapid"], "--tide-model pygtide"),
        (["--tide", "tide.dat", "--polar-iers", "predicted"], "--polar-model iers"),
        (["--tide", "tide.dat", "--ocean-station", "A"], "requires --ocean-blq"),
        (["--tide", "tide.dat", "--ocean-height", "0"], "requires --ocean-blq"),
        (
            ["--tide", "tide.dat", "--ocean-recorded-elevation", "0"],
            "requires --ocean-blq",
        ),
        (["--tide", "tide.dat", "--ocean-iers", "final"], "requires --ocean-blq"),
        (["--tide", "tide.dat", "--ocean-admittance", "auto"], "requires --ocean-blq"),
        (["--tide", "tide.dat", "--ocean-admittance", "full"], "requires --ocean-blq"),
        (["--tide", "tide.dat", "--ocean-blq", "missing.blq"], "BLQ file not found"),
        (
            [
                "--tide-model",
                "pygtide",
                "--tide",
                "tide.dat",
                "--ocean-blq",
                "sites.blq",
            ],
            "either --tide or --ocean-blq",
        ),
    ],
)
def test_invalid_model_options(tmp_path, monkeypatch, capsys, options, message):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tide.dat").touch()

    with pytest.raises(SystemExit) as error:
        gabl.main([".", *options])

    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert not list(tmp_path.glob("*.txt"))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ([], "--prolet-ocean embedded"),
        (["--ocean-blq", "site.blq"], "--prolet-ocean separate"),
        (
            ["--prolet-ocean", "embedded", "--ocean-blq", "site.blq"],
            "--prolet-ocean separate",
        ),
        (
            ["--prolet-ocean", "replay", "--ocean-blq", "site.blq"],
            "--prolet-ocean separate",
        ),
        (
            [
                "--tide-model",
                "pygtide",
                "--ellipsoidal-height",
                "280",
                "--prolet-ocean",
                "separate",
            ],
            "only to PROLET BODY",
        ),
    ],
)
def test_ambiguous_ocean_sources_leave_existing_reports_untouched(
    tmp_path, monkeypatch, capsys, options, message
):
    monkeypatch.chdir(tmp_path)
    Path("tide.dat").touch()
    Path("site.blq").touch()
    Path("final.txt").write_text("previous result")
    Path("ocean_loading.json").write_text("{}")

    with pytest.raises(SystemExit) as error:
        gabl.main([".", "--tide", "tide.dat", *options])

    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert Path("final.txt").read_text() == "previous result"
    assert Path("ocean_loading.json").read_text() == "{}"


def test_displacement_blq_is_rejected_before_loading_drops(tmp_path, capsys):
    rows = ((0.0,) * 11,) * 3
    site = BLQStation(
        name="A", longitude_deg=15, latitude_deg=48, amplitudes=rows, phases_deg=rows
    )
    path = tmp_path / "displacement.blq"
    write_blq(
        path, BLQTable(quantity="displacement", units=("m",) * 3, stations=(site,))
    )
    tide = tmp_path / "tide.dat"
    tide.touch()

    args = [str(tmp_path), "--tide", str(tide), "--prolet-ocean", "separate"]
    with pytest.raises(SystemExit) as error:
        gabl.main([*args, "--ocean-blq", str(path)])

    assert error.value.code == 2
    assert "gravity or gravity+tilt" in capsys.readouterr().err


@pytest.mark.parametrize("epoch", ["2024-12-31 23:59:59", "2025-01-01 00:01:01"])
def test_prolet_must_bracket_every_drop(tmp_path, epoch):
    path = tmp_path / "tide.dat"
    path.write_text("20250101 000000 110 100 10\n20250101 000100 120 100 20\n")
    data = pd.DataFrame({"g": [10.0]}, index=pd.to_datetime([epoch]))
    project = GABLProject(data=data)

    with pytest.raises(ValueError, match="cover all UTC drop times"):
        gabl._file_term(project, path, "ocean")
