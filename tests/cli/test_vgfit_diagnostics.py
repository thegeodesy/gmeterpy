"""Scientific and CLI checks for conditioned, weighted and diagnostic fits."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.linalg import block_diag

import gmeterpy.units as u
from gmeterpy.cli.vgfit import main
from gmeterpy.models.vgg import FloatingGravityFit

EXAMPLE = Path(__file__).parents[2] / "examples/vgfit/makinen2010_table1.csv"


@pytest.fixture
def survey(tmp_path):
    path = tmp_path / "survey.csv"
    path.write_text(
        "set_id,h1,h2,delta_g,s1,s2\n"
        "A,0,500,-149,1,2\nA,0,1000,-295,1,3\nA,500,1000,-146,2,3\n"
        "B,0,500,-151,2,1\nB,0,1000,-293,2,2\n"
        "C,0,500,-155,1,1\nC,0,1000,-294,1,1\n"
    )
    return path


def _reference(blocks):
    # Work directly with two independent ties per set. Shared endpoints
    # induce off-diagonal entries even with independent level errors.
    b = np.array([[-1, 1, 0], [-1, 0, 1]])
    covariance = block_diag(*[b @ c @ b.T for c in blocks])
    x = np.tile([[0.5, 0.25], [1.0, 1.0]], (3, 1))
    y = np.array([-149, -295, -151, -293, -155, -294])
    precision = np.linalg.inv(covariance)
    estimates = np.linalg.inv(x.T @ precision @ x)
    beta = estimates @ x.T @ precision @ y
    residual = y - x @ beta
    return beta, estimates, residual @ precision @ residual


@pytest.mark.parametrize("correlated", [False, True])
def test_level_weighting_against_direct_tie_gls(survey, tmp_path, capsys, correlated):
    blocks = [np.diag(row).astype(float) for row in ([1, 4, 9], [4, 1, 4], [1, 1, 1])]
    if correlated:
        blocks[0][0, 2] = blocks[0][2, 0] = -1.2
        blocks[1][1, 2] = blocks[1][2, 1] = 0.5
        document = {
            key: dict(heights_m=[1, 0.5, 0], covariance_ugal2=c[::-1, ::-1].tolist())
            for key, c in zip("ABC", blocks, strict=True)
        }
        path = tmp_path / "levels.json"
        path.write_text(json.dumps(document))
        options = ["--level-covariance", str(path)]
    else:
        options = ["--weights", "s1", "s2"]
    main(
        [
            str(survey),
            *options,
            "--json",
            "--output",
            "report,json,residuals",
            "-o",
            str(tmp_path),
            "--format",
            "svg",
            "--loso",
            "--compare",
            "1",
            "2",
            "--transfer",
            "0",
            "1",
        ]
    )
    fit = json.loads(capsys.readouterr().out)
    assert fit == json.loads((tmp_path / "survey_vgg_fit.json").read_text())
    beta, cov, chi2 = _reference(blocks)
    np.testing.assert_allclose(fit["coefficients"][1:], beta, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(fit["covariance"])[1:, 1:], cov, rtol=1e-10)
    assert fit["reduced_chi_square"] == pytest.approx(chi2 / 4)
    assert fit["transfers"][0]["gravity_difference_uncertainty"] == pytest.approx(
        np.sqrt(cov.sum())
    )
    assert fit["comparison"][1]["aic"] is not None
    assert fit["comparison"][1]["aicc"] is None
    assert len(fit["leave_one_set_out"]) == 3
    assert "Reduced chi-square" in (tmp_path / "survey_vgg_fit.txt").read_text()
    assert (tmp_path / "survey_vgg_fit_residuals.svg").is_file()
    assert not (tmp_path / "survey_vgg_fit.svg").exists()
    assert len(fit["outputs"]) == 3


def test_known_level_scale_changes_only_uncertainty(survey, capsys):
    args = [str(survey), "-s", "--weights", "s1", "s2", "--json", "--loso"]
    main(args)
    a = json.loads(capsys.readouterr().out)
    lines = survey.read_text().splitlines()
    for i in range(1, len(lines)):
        rest, s1, s2 = lines[i].rsplit(",", 2)
        lines[i] = f"{rest},{2 * int(s1)},{2 * int(s2)}"
    survey.write_text("\n".join(lines))
    main(args)
    b = json.loads(capsys.readouterr().out)
    np.testing.assert_allclose(a["coefficients"], b["coefficients"])
    np.testing.assert_allclose(4 * np.array(a["covariance"]), b["covariance"])
    for old, new in zip(a["leave_one_set_out"], b["leave_one_set_out"], strict=True):
        assert new["refit_max_uncertainty"] == pytest.approx(
            2 * old["refit_max_uncertainty"]
        )


@pytest.mark.parametrize(
    ("value", "message"),
    [("0", "positive"), ("-1", "positive"), ("nan", "positive"), ("2", "Conflicting")],
)
def test_invalid_shared_level_uncertainties(survey, capsys, value, message):
    survey.write_text(survey.read_text().replace("-149,1,2", f"-149,{value},2"))
    with pytest.raises(SystemExit) as exc:
        main([str(survey), "-s", "--weights", "s1", "s2"])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "matrix", [[[1, 2], [2, 1]], [[1, 0], [1, 1]], [[1, 0], [0, float("nan")]]]
)
def test_reject_invalid_level_covariance(matrix):
    prepared = FloatingGravityFit.prepare_ties(
        [0] * u.m, [1] * u.m, [-300] * u.uGal, set_id=["A"]
    )
    with pytest.raises(ValueError):
        prepared.with_covariance(np.array(matrix) * u.uGal**2)


def test_large_datum_and_physical_offset_covariance():
    h = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    y = -300 * h + 12 * h**2 + np.array([0, 0.3, -0.1, 0.2, -0.2])

    def solve(datum):
        return FloatingGravityFit().fit(
            np.full(4, datum) * u.m,
            (h[1:] + datum) * u.m,
            y[1:] * u.uGal,
            set_id=[1] * 4,
        )

    base = solve(0.0)
    datum = 10000.0
    other = solve(datum)
    t = np.array([[1, -datum, datum**2], [0, 1, -2 * datum], [0, 0, 1]])
    np.testing.assert_allclose(other.params, t @ base.params, rtol=1e-11)
    np.testing.assert_allclose(
        other.parameter_covariance,
        t @ base.parameter_covariance.to_numpy() @ t.T,
        rtol=1e-10,
    )
    np.testing.assert_allclose(other.residuals, base.residuals, atol=1e-10)
    assert other.scaled_condition < 10
    assert other.regression.condition_number > 1e12
    assert other.fitted_model.gravity_difference(datum * u.m, (datum + 1) * u.m)[
        0
    ].value == pytest.approx(
        base.fitted_model.gravity_difference(0 * u.m, 1 * u.m)[0].value
    )


def test_terminal_and_selected_paths(tmp_path, capsys):
    main([str(EXAMPLE), "--output", "terminal", "-o", str(tmp_path)])
    captured = capsys.readouterr()
    assert "Residual SD" in captured.err and not captured.out
    assert not list(tmp_path.iterdir())
    main([str(EXAMPLE), "--output", "report", "-o", str(tmp_path)])
    assert len(capsys.readouterr().out.splitlines()) == 1
    main([str(EXAMPLE), "--output", "json", "-o", str(tmp_path)])
    paths = {p.suffix for p in tmp_path.iterdir()}
    assert paths == {".json", ".txt"}
    with pytest.raises(SystemExit):
        main([str(EXAMPLE), "--output", "plot,json", "-o", str(tmp_path)])
    assert not list(tmp_path.glob("*.png"))


def test_residual_figure_and_no_leaks(tmp_path, monkeypatch):
    import gmeterpy.plotting.vgg as plots

    figures = []
    original = plots.residual_plot

    def inspect(*args):
        fig = original(*args)
        figures.append(fig)
        return fig

    monkeypatch.setattr(plots, "residual_plot", inspect)
    main([str(EXAMPLE), "--residuals", "-o", str(tmp_path), "--format", "pdf"])
    fig = figures[0]
    assert len(fig.axes) == 4
    assert sum(len(c.get_offsets()) for c in fig.axes[0].collections) == 12
    assert not plt.fignum_exists(fig.number)
    assert len(list(tmp_path.glob("*.pdf"))) == 2
    assert len(list(tmp_path.glob("*.txt"))) == 1


@pytest.mark.parametrize(
    "options",
    [
        ["--output", "bogus"],
        ["--residuals", "-s"],
        ["--weights", "s1", "s2", "--level-covariance", "file"],
    ],
)
def test_output_conflicts(options, tmp_path):
    with pytest.raises(SystemExit) as exc:
        main([str(EXAMPLE), "-o", str(tmp_path), *options])
    assert exc.value.code == 2 and not list(tmp_path.iterdir())
