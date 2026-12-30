"""Validation and input controls for directed vertical surveys."""

import sys
from pathlib import Path

import pytest

from gmeterpy.cli.vgfit import main

EXAMPLES = Path(__file__).parents[3] / "examples/vgfit"
ABOA = EXAMPLES / "makinen2010_table1.csv"
SOCHI = EXAMPLES / "sochi.csv"


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["vgfit", *map(str, args)])
    main()


def test_check_without_fit(monkeypatch, capsys, tmp_path):
    from gmeterpy.analysis import vertical_review

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        vertical_review,
        "fit_vertical_survey",
        lambda *a, **kw: pytest.fail("unexpected fit"),
    )
    run(monkeypatch, ABOA, "--check")
    output = capsys.readouterr().out
    assert "dof 5" in output and "redundant_ids [6, 9]" in output
    assert not list(tmp_path.iterdir())


def test_check_failures(monkeypatch, capsys, tmp_path):
    path = tmp_path / "ties.csv"
    path.write_text("runn,level_1,level_2,delta_g\na,0,100,-30\nb,0,100,-31\n")
    with pytest.raises(SystemExit):
        run(monkeypatch, path, "--check")
    assert "rank" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run(monkeypatch, SOCHI, "--check", "--transfer", 0, 1)
    assert "cannot be combined" in capsys.readouterr().err
