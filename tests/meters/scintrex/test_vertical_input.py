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


def test_labelled_tie_covariance(tmp_path, monkeypatch, capsys):
    import json

    import numpy as np
    import pandas as pd

    from gmeterpy.analysis import fit_vertical_survey
    from gmeterpy.io import read_vertical_ties

    matrix = np.diag(np.arange(1, 10, dtype=float)) + 0.2
    keys = list(range(9, 0, -1))
    path = tmp_path / "ties.json"
    path.write_text(json.dumps(dict(keys=keys, covariance_ugal2=matrix.tolist())))
    run(monkeypatch, ABOA, "--tie-covariance", path, "--json", "-o", tmp_path)
    result = json.loads((tmp_path / "makinen2010_table1_vgg_fit.json").read_text())
    expected = fit_vertical_survey(
        read_vertical_ties(ABOA),
        station="Aboa",
        height_datum="mark",
        tie_covariance=pd.DataFrame(matrix, index=keys, columns=keys),
    )
    assert result["dof"] == 7 and result["graph"] == []
    np.testing.assert_allclose(
        result["amplitudes_ugal"],
        expected.amplitudes.nominal.magnitude,
        atol=1e-10,
        rtol=0,
    )
    assert "Level scatter" not in capsys.readouterr().out


def test_level_covariance(tmp_path, monkeypatch, capsys):
    import json

    import numpy as np

    from gmeterpy.io import read_vertical_ties

    rows = read_vertical_ties(ABOA)
    keys = sorted(
        {(r.runn, h) for r in rows.itertuples() for h in (r.level_1, r.level_2)}
    )
    file = tmp_path / "levels.json"
    file.write_text(
        json.dumps(dict(keys=keys, covariance_ugal2=np.eye(len(keys)).tolist()))
    )
    run(monkeypatch, ABOA, "--level-covariance", file, "--check")
    assert "dof 5" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run(monkeypatch, SOCHI, "--level-covariance", file, "--check")
    assert "axes" in capsys.readouterr().err


@pytest.mark.parametrize(
    "values", [[[1, 2], [2, 1]], [[1, 1], [0, 1]], [[1]], [[True, 0], [0, 1]]]
)
def test_bad_covariance(values):
    import json
    from io import StringIO

    from gmeterpy.io import read_vertical_covariance

    with pytest.raises(ValueError):
        read_vertical_covariance(
            StringIO(json.dumps(dict(keys=[1, 2], covariance_ugal2=values))), kind="tie"
        )
