"""Regression tests for vgfit input formats, comparisons and validation."""

import hashlib
import json
import shlex
from pathlib import Path

import numpy as np
import pytest

from gmeterpy.cli.vgfit import main
from gmeterpy.models.vgg import FloatingGravityFit

EXAMPLE = Path(__file__).parents[2] / "examples/vgfit/makinen2010_table1.csv"


def test_comparison_metrics_and_single_preparation(monkeypatch, capsys):
    calls = []
    prepare = FloatingGravityFit.prepare_ties

    def count(*args, **kwargs):
        calls.append(1)
        return prepare(*args, **kwargs)

    monkeypatch.setattr(FloatingGravityFit, "prepare_ties", staticmethod(count))
    main(
        [
            str(EXAMPLE),
            "-d",
            "1",
            "--compare",
            "1",
            "2",
            "3",
            "2",
            "5",
            "7",
            "--loso",
            "-s",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert len(calls) == 1
    assert payload["degree"] == 1
    rows = payload["comparison"]
    assert [r["degree"] for r in rows] == [1, 2, 3, 5, 7]
    scores = np.array([45.89675413028724, 44.66347889170641, 50.96296694595431])
    delta = scores - scores.min()
    weights = np.exp(-delta / 2)
    np.testing.assert_allclose([r["delta_aicc"] for r in rows[:3]], delta, atol=1e-9)
    np.testing.assert_allclose(
        [r["akaike_weight"] for r in rows[:3]], weights / weights.sum()
    )
    assert [row["rank"] for row in rows[:3]] == [6, 7, 8]
    assert rows[2]["condition_number"] > rows[1]["condition_number"]
    assert rows[0]["max_transfer_uncertainty_ugal"] == pytest.approx(
        np.sqrt(payload["covariance"][1][1]) * (1.311 - 0.047)
    )
    assert rows[3]["aicc"] is None and rows[4]["akaike_weight"] is None


@pytest.mark.parametrize("encoding", ["utf-8-sig", "cp1251"])
def test_localized_csv(tmp_path, capsys, encoding):
    source = tmp_path / "field.csv"
    text = (
        "# survey\n set ; low ; high ; change ; campaign_id ;note\n"
        "1;0;0,5;-149,5;01;Прибор #1\n1;0;1;-295,5;01;набор\n"
        '  # repeat\n1;0;0,5;-150,5;02;"прибор\n#2"\n1;0;1;-294,5;02;поле\n'
    )
    raw = text.encode(encoding)
    source.write_bytes(raw)
    args = [
        str(source),
        "--delimiter",
        ";",
        "--decimal",
        ",",
        "--comment",
        "#",
        "--encoding",
        encoding,
        "--columns",
        "set",
        "low",
        "high",
        "change",
        "--height-unit",
        "m",
        "--sets",
    ]
    main([*args, "-s", "--json"])
    original = json.loads(capsys.readouterr().out)
    assert original["provenance"]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert [row["set_id"] for row in original["set_summary"]] == ["01/1", "02/1"]
    np.testing.assert_allclose(original["coefficients"], [0, -305, 10], atol=1e-8)
    assert "--delimiter=;" in shlex.split(original["provenance"]["command"])


@pytest.mark.parametrize("delimiter", ["tab", r"\t"])
def test_tab_bom_and_aliases(tmp_path, capsys, delimiter):
    path = tmp_path / "field.tsv"
    path.write_text(
        "run_id\th1_m\th2_m\tdg_mgal\nA\t0\t0.5\t-0.150\nA\t0\t1\t-0.296\n",
        encoding="utf-8-sig",
    )
    main([str(path), "--delimiter", delimiter, "-d", "1", "-s", "--json"])
    fit = json.loads(capsys.readouterr().out)
    assert fit["provenance"]["height_unit"] == "m"
    assert fit["provenance"]["gravity_unit"] == "mGal"
    assert fit["coefficients"][1] == pytest.approx(-296)


@pytest.mark.parametrize(
    "options",
    [
        ["--encoding", "unknown-codec"],
        ["--delimiter", "::"],
        ["--decimal", ","],
        ["--columns", "set_id", "missing", "upper_height_m", "gravity_difference_ugal"],
    ],
)
def test_invalid_csv_options(options, capsys):
    with pytest.raises(SystemExit) as exc:
        main([str(EXAMPLE), "-s", *options])
    assert exc.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


def test_check_and_fit_share_cell_validation(tmp_path, capsys):
    source = tmp_path / "invalid.csv"
    source.write_text(
        "campaign_id,set_id,h1,h2,delta_g\nA,1,abc,500,-150\n, ,0,inf,xyz\n"
    )
    for mode in ("--summary-only", "--check"):
        with pytest.raises(SystemExit) as exc:
            main([str(source), mode])
        assert exc.value.code == 2
        errors = capsys.readouterr().err.splitlines()
        if mode == "--summary-only":
            assert len(errors) == 1
            first = errors[0]
            assert "'h1'" in first and "data row 1" in first
        else:
            assert errors[0] == first
            assert len(errors) == 5
            for name in ("h2", "delta_g", "set_id", "campaign_id"):
                assert any(
                    f"'{name}'" in line and "data row 2" in line for line in errors
                )
