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


@pytest.mark.parametrize("kind", ["tie", "level"])
def test_exclusion_provenance_and_weighting(tmp_path, monkeypatch, kind):
    import json

    import numpy as np
    import pandas as pd

    from gmeterpy.analysis import review_vertical_survey
    from gmeterpy.io import read_vertical_ties

    rows = read_vertical_ties(ABOA)
    if kind == "tie":
        keys = rows.index.tolist()[::-1]
    else:
        keys = sorted(
            {(r.runn, h) for r in rows.itertuples() for h in (r.level_1, r.level_2)},
            reverse=True,
        )
    matrix = np.diag(np.arange(1, len(keys) + 1)) + 0.1
    path = tmp_path / "cov.json"
    path.write_text(json.dumps(dict(keys=keys, covariance_ugal2=matrix.tolist())))
    run(
        monkeypatch,
        ABOA,
        "--" + kind + "-covariance",
        path,
        "-x",
        "2004/4",
        "--reason",
        "sensitivity trial",
        "--json",
        "--loso",
        "-o",
        tmp_path,
    )
    result = json.loads((tmp_path / "makinen2010_table1_vgg_fit.json").read_text())
    assert result["exclusions"] == [
        dict(
            set_id=["2004", "4"],
            observation_ids=[4, 5, 6],
            source_records=[4, 5, 6],
            reason="sensitivity trial",
        )
    ]
    assert [r["observation_id"] for r in result["observations"]] == [1, 2, 3, 7, 8, 9]
    assert len(result["omissions"]) == 4

    keep = [
        i
        for i, k in enumerate(keys)
        if (k not in [4, 5, 6] if kind == "tie" else k[0] != ("2004", "4"))
    ]
    labels = pd.Index([keys[i] for i in keep], tupleize_cols=False)
    block = pd.DataFrame(matrix[np.ix_(keep, keep)], index=labels, columns=labels)
    expected = review_vertical_survey(
        rows.drop(index=[4, 5, 6]),
        station="Aboa",
        height_datum="mark",
        **{kind + "_covariance": block},
    )
    np.testing.assert_allclose(
        result["covariance_ugal2"],
        expected.report()["covariance_ugal2"],
        rtol=0,
        atol=1e-9,
    )


@pytest.mark.parametrize(
    "args", [["-x", "4"], ["--reason", "test"], ["-x", "2004/4", "-x", "2004/4"]]
)
def test_invalid_exclusions(monkeypatch, args):
    with pytest.raises(SystemExit):
        run(monkeypatch, ABOA, "--check", *args)


def test_exclusion_requires_complete_covariance(tmp_path, monkeypatch, capsys):
    import json

    import numpy as np

    path = tmp_path / "partial.json"
    path.write_text(
        json.dumps(dict(keys=list(range(3, 10)), covariance_ugal2=np.eye(7).tolist()))
    )
    with pytest.raises(SystemExit):
        run(monkeypatch, SOCHI, "--check", "-x", "1", "--tie-covariance", path)
    assert "complete input" in capsys.readouterr().err


def test_field_csv(monkeypatch, capsys, tmp_path):
    from gmeterpy.io import read_vertical_ties

    path = tmp_path / "survey.csv"
    path.write_bytes(
        (
            '  # header "note\nstation;runn;level_1;level_2;delta_g;meter\n'
            'ЖД;01;0;0,5;-150,2;"CG-5 #0443; A"\n'
            '# comment\nЖД;02;0;1;-300,1;"first\n# second"\n'
        ).encode("cp1251")
    )
    rows = read_vertical_ties(
        path,
        encoding="cp1251",
        delimiter=";",
        decimal=",",
        comment="#",
        height_unit="m",
    )
    assert rows.level_2.tolist() == [500, 1000]
    assert rows.raw_delta_g.tolist() == ["-150,2", "-300,1"]
    assert rows.raw_meter.tolist() == ["CG-5 #0443; A", "first\n# second"]
    assert rows.runn.tolist() == ["01", "02"]
    assert rows.source_record.tolist() == [1, 2]
    run(
        monkeypatch,
        path,
        "--check",
        "-d",
        1,
        "--delimiter",
        ";",
        "--decimal",
        ",",
        "--encoding",
        "cp1251",
        "--comment",
        "#",
        "--height-unit",
        "m",
    )
    assert "ЖД" in capsys.readouterr().out


def test_tab_and_bom(tmp_path, monkeypatch, capsys):
    path = tmp_path / "field.tsv"
    path.write_bytes(
        SOCHI.read_bytes().replace(b",", b"\t").decode().encode("utf-8-sig")
    )
    run(monkeypatch, path, "--check", "--delimiter", "tab")
    assert "records 9" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run(
            monkeypatch,
            path,
            "--check",
            "--delimiter",
            "tab",
            "--encoding",
            "no-such-encoding",
        )
    assert "Unknown CSV encoding" in capsys.readouterr().err


def test_stdout_modes(tmp_path, monkeypatch, capsys):
    import json

    monkeypatch.chdir(tmp_path)
    run(monkeypatch, SOCHI, "--json-stdout", "--check", "-x", "1")
    check = json.loads(capsys.readouterr().out)
    assert check["records"] == 7 and check["exclusions"][0]["observation_ids"] == [1, 2]
    run(
        monkeypatch,
        "-i",
        SOCHI,
        "--json-stdout",
        "--transfer",
        0.8,
        1.2,
        "--compare",
        "--loso",
    )
    report = json.loads(capsys.readouterr().out)
    assert report["transfers"][0]["change_ugal"] == pytest.approx(
        -131.611768, abs=5e-7, rel=0
    )
    assert len(report["omissions"]) == 8
    run(
        monkeypatch,
        SOCHI,
        "-s",
        "--transfer",
        0.8,
        1.3,
        "--allow-extrapolation",
        "--compare",
    )
    summary = capsys.readouterr().out
    assert "9 fitted ties in 8 sets" in summary and "2 extrapolated" in summary
    assert "-163.952280" in summary and "(extrapolated)" in summary
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "args",
    [
        ["--json-stdout", "--json"],
        ["-s", "--loso"],
        ["--json-stdout", "-o", "out"],
        ["--json-stdout", "--highlight", "1"],
    ],
)
def test_output_conflicts(monkeypatch, args):
    with pytest.raises(SystemExit):
        run(monkeypatch, SOCHI, *args)


def test_json_pipe():
    import json
    import subprocess

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from gmeterpy.cli.vgfit import main; main()",
            "-",
            "--json-stdout",
            "--check",
        ],
        input=SOCHI.read_bytes(),
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout)["records"] == 9
