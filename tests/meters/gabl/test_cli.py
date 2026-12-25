"""Validate GABL correction settings before fitting or writing reports."""

import pandas as pd
import pytest

from gmeterpy.cli import gabl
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


def test_unknown_ini_model_is_not_a_fallback(tmp_path, capsys):
    path = tmp_path / "gabl.ini"
    path.write_text("[ProjectParams]\npolar_model = bogus\n")

    with pytest.raises(SystemExit) as error:
        gabl.main([str(tmp_path), "-c", str(path)])

    assert error.value.code == 2
    assert "polar_model" in capsys.readouterr().err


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


@pytest.mark.parametrize("epoch", ["2024-12-31 23:59:59", "2025-01-01 00:01:01"])
def test_prolet_must_bracket_every_drop(tmp_path, epoch):
    path = tmp_path / "tide.dat"
    path.write_text("20250101 000000 110 100 10\n20250101 000100 120 100 20\n")
    data = pd.DataFrame({"g": [10.0]}, index=pd.to_datetime([epoch]))
    project = GABLProject(data=data)

    with pytest.raises(ValueError, match="cover all UTC drop times"):
        gabl._file_term(project, path, "ocean")
