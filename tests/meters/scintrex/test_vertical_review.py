"""End-to-end vertical survey inspection."""

from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from thegeodesy import u

from gmeterpy.analysis import (
    fit_vertical_survey,
    review_vertical_survey,
    validate_vertical_survey,
    vertical_closures,
)
from gmeterpy.io import read_vertical_ties

EXAMPLES = Path(__file__).parents[3] / "examples/vgfit"


def test_graph_and_campaigns():
    rows = read_vertical_ties(
        StringIO(
            "campaign_id,runn,a,b,d,tie_id\nA,01,0,1,-.3,x\nA,01,1,2,-.3,y\nA,01,2,0,.601,z\nB,01,0,1,-.31,w\nB,01,2,3,-.29,q"
        ),
        columns=dict(level_1="a", level_2="b", delta_g="d"),
        height_unit="m",
        gravity_unit="mGal",
    )
    checks = vertical_closures(rows)
    assert rows.runn.iloc[0] == ("A", "01")
    assert checks.components.tolist() == [1, 1, 1, 2, 2]
    assert checks.tree_edge.tolist() == [True, True, False, True, True]
    assert checks.loc["z", "closure_ugal"] == pytest.approx(1)
    assert rows.loc["y", "level_1"] == 1000


def test_aboa_graph():
    rows = read_vertical_ties(EXAMPLES / "makinen2010_table1.csv")
    checks = vertical_closures(rows)
    assert checks.index[~checks.tree_edge].tolist() == [6, 9]
    np.testing.assert_allclose(checks.closure_ugal.dropna(), 0, atol=1e-10)
    fit = fit_vertical_survey(
        rows[checks.tree_edge], station="Aboa", height_datum="marker"
    )
    assert fit.dof == 5
    assert fit.difference(0.1 * u.m, 1 * u.m).nominal.magnitude < 0


@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize(
    "inspect_survey",
    [vertical_closures, validate_vertical_survey, review_vertical_survey],
)
def test_missing_redundant_tie_id(inspect_survey, composite):
    import pandas as pd

    rows = read_vertical_ties(EXAMPLES / "makinen2010_table1.csv")
    # The last tie closes a triangle and drops out before the profile fit.
    records = [*rows.index[:-1], None]
    rows.index = (
        pd.MultiIndex.from_arrays([rows.runn, records]) if composite else records
    )
    options = (
        {}
        if inspect_survey is vertical_closures
        else dict(station="Aboa", height_datum="marker")
    )

    with pytest.raises(ValueError, match="tie IDs"):
        inspect_survey(rows, **options)


@pytest.mark.parametrize("degree", [1, 2])
def test_profile_review(degree):
    rows = read_vertical_ties(EXAMPLES / "sochi.csv")
    fit = fit_vertical_survey(rows, station="Sochi", height_datum="mark", degree=degree)
    h = np.array([0.7, 1.1])
    gradient = fit.gradient(70 * u.cm)
    assert fit.profile.gradient(h)[0] == pytest.approx(gradient.nominal.magnitude)
    np.testing.assert_allclose(
        fit.profile.curvature(h), fit.curvature().nominal.magnitude
    )
    # The midpoint rule integrates a linear gradient exactly, including its errors.
    delta = fit.difference(0.4 * u.m, 1 * u.m) - gradient * (0.6 * u.m)
    assert abs(delta.nominal.magnitude) < 1e-10
    assert delta.uncertainty.std.magnitude < 1e-10
    with pytest.raises(ValueError, match="range"):
        fit.gradient(2 * u.m)
    assert fit.set_diagnostics["count"].tolist() == [2] + [1] * 7
    d = fit.diagnostics
    np.testing.assert_allclose(
        d.prediction_ugal,
        fit.profile.difference(
            rows.level_1.to_numpy() / 1000, rows.level_2.to_numpy() / 1000
        ),
        atol=1e-10,
        rtol=0,
    )
    assert np.isfinite(d.standardised).all()


def test_transfer_shifts_and_failed_refits():
    ties = read_vertical_ties(
        StringIO(
            "runn,level_1,level_2,delta_g\nA,0,500,-150\nB,0,500,-160\nA,0,1000,-300\nB,0,1000,-320"
        )
    )
    options = dict(station="A", height_datum="mark", degree=1)
    with pytest.raises(ValueError, match="range"):
        review_vertical_survey(ties, transfers=[(0.5, 1.5)], **options)
    review = review_vertical_survey(
        ties,
        transfers=[(0.5, 1), (0.5, 1.5)],
        compare=True,
        allow_extrapolation=True,
        **options,
    )
    np.testing.assert_allclose(
        review.omissions.shift_ugal, [-5, -10, 5, 10], rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        review.predictions.error_ugal, [10, -10, 20, -20], rtol=0, atol=1e-10
    )
    assert review.comparison.predicted.tolist() == [4, 0]
    assert review.comparison.failures.iloc[1]
    failed = review_vertical_survey(ties.iloc[:2], **options)
    assert failed.omissions.error.notna().all()


def test_correlated_refit_and_interior_peak():
    import pandas as pd

    from gmeterpy.analysis.vertical_review import _peak

    assert _peak([-2, 1], 0, 2) == 1
    rows = read_vertical_ties(EXAMPLES / "sochi.csv")
    cov = pd.DataFrame(np.eye(9) + 0.2, index=rows.index, columns=rows.index)
    options = dict(station="Sochi", height_datum="mark")
    review = review_vertical_survey(rows, tie_covariance=cov.iloc[::-1], **options)
    kept = rows.iloc[2:]
    check = fit_vertical_survey(kept, tie_covariance=cov.iloc[2:, 2:], **options)
    assert review.omissions.iloc[0].a1_std_ugal == pytest.approx(
        check.amplitudes.uncertainty.std.magnitude[0]
    )


def test_report_and_figure():
    import json

    import matplotlib.pyplot as plt

    rows = read_vertical_ties(EXAMPLES / "makinen2010_table1.csv")
    review = review_vertical_survey(
        rows[vertical_closures(rows).tree_edge],
        station="Aboa",
        height_datum="marker",
        compare=True,
    )
    report = json.loads(json.dumps(review.report(), allow_nan=False))
    assert report["sets"][0]["runn"] == ["1994", "1"]
    assert len(report["held_out"]) == 7
    assert report["comparison"][1]["predicted"] == 7
    assert report["ties"][0]["observation_id"] == 1
    figure = review.plot(highlight=("1994", "1"))
    figure.canvas.draw()
    assert len(figure.axes) == 2
    assert figure.axes[1].get_legend().get_texts()[0].get_text() == "Set 1994/1"
    assert len(figure.axes[1].collections[0].get_offsets()) == 7
    plt.close(figure)
    with pytest.raises(ValueError, match="Unknown"):
        review.plot(highlight="missing")


def test_directed_cli(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from gmeterpy.cli.vgfit import main

    path = EXAMPLES / "makinen2010_table1.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vgfit",
            str(path),
            "-n",
            "Aboa",
            "--datum",
            "marker",
            "--transfer",
            ".8",
            "1.2",
            "--transfer",
            ".3",
            ".8",
            "--loso",
            "--compare",
            "--json",
            "--highlight",
            "2004/4",
            "--residuals",
            "-o",
            str(tmp_path),
        ],
    )
    main()
    assert "Residuals" in capsys.readouterr().out
    report = json.loads((tmp_path / "makinen2010_table1_vgg_fit.json").read_text())
    assert len(report["graph"]) == 9 and len(report["ties"]) == 7
    assert len(report["held_out"]) == len(report["observations"]) == 9
    assert len(report["omissions"]) == 10
    assert report["transfers"][0]["change_ugal"] == pytest.approx(-163.053050, abs=5e-7)
    with pytest.raises(SystemExit):
        main()
    assert "Output exists" in capsys.readouterr().err


def test_ambiguous_csv():
    with pytest.raises(ValueError, match="headers"):
        read_vertical_ties(StringIO("runn,level_1,level_2,delta_g,delta_g\n1,0,1,2,3"))
    with pytest.raises(ValueError, match="Duplicate"):
        read_vertical_ties(
            StringIO("tie_id,runn,level_1,level_2,delta_g\na,1,0,1,2\na,1,1,2,3")
        )


def test_nonclosing_independent_ties(tmp_path, monkeypatch, capsys):
    import sys

    import pandas as pd

    from gmeterpy.cli.vgfit import main

    path = tmp_path / "independent.csv"
    path.write_text(
        "runn,level_1,level_2,delta_g\n1,0,500,-150\n1,500,1000,-150\n1,0,1000,-301\n"
    )
    monkeypatch.setattr(sys, "argv", ["vgfit", str(path)])
    with pytest.raises(SystemExit):
        main()
    assert "Nonclosing" in capsys.readouterr().err

    rows = read_vertical_ties(path)
    covariance = pd.DataFrame(np.eye(3), index=rows.index, columns=rows.index)
    fit = fit_vertical_survey(
        rows, station="A", height_datum="mark", tie_covariance=covariance
    )
    assert fit.dof == 1
    np.testing.assert_allclose(
        fit.table.residual_ugal, [1 / 3, 1 / 3, -1 / 3], rtol=0, atol=1e-10
    )


def test_aboa_comparison_preserves_all_ties_and_invariant_scores():
    rows = read_vertical_ties(EXAMPLES / "makinen2010_table1.csv")
    reverse = rows.assign(
        level_1=rows.level_2, level_2=rows.level_1, delta_g=-rows.delta_g
    )
    for ties in (
        rows,
        rows.iloc[::-1],
        reverse.sample(frac=1, random_state=42),
        rows.drop(index=[5, 8]),
    ):
        review = review_vertical_survey(
            ties, station="Aboa", height_datum="marker", compare=True
        )
        assert review.predictions.index.equals(ties.index)
        assert review.comparison.contrasts.tolist() == [7, 7]
        assert review.comparison.predicted.tolist() == [len(ties)] * 2
        assert review.comparison.extrapolated.tolist() == [0, 0]
        # Reference rounded to six decimals in µGal.
        np.testing.assert_allclose(
            review.comparison.rms_ugal, [4.688860, 2.784356], atol=5e-7, rtol=0
        )
        # For three levels the centred sum of squares equals the sum of
        # squared pairwise differences divided by three, regardless of origin.
        if len(ties) == 9:
            errors = review.predictions.error_ugal.sort_index().to_numpy()
            expected = np.sqrt(
                (sum(errors[:3] ** 2) / 2 + sum(errors[3:] ** 2) / 3) / 7
            )
            assert review.comparison.rms_ugal.iloc[1] == pytest.approx(
                expected, abs=1e-10, rel=0
            )


def test_composite_observation_ids_and_partial_coverage():
    import json

    import pandas as pd

    rows = read_vertical_ties(EXAMPLES / "sochi.csv")
    rows.index = pd.MultiIndex.from_arrays(
        [rows.runn, rows.index], names=["runn", "record"]
    )
    rows["observation_id"] = "legacy"
    review = review_vertical_survey(
        rows, station="Sochi", height_datum="mark", compare=True
    )
    report = json.loads(json.dumps(review.report(), allow_nan=False))
    assert report["ties"][0]["observation_id"] == ["1", 1]
    assert report["ties"][0]["source_observation_id"] == "legacy"
    assert report["held_out"][0]["observation_id"] == ["1", 1]
    assert review.comparison.extrapolated.tolist() == [2, 2]
    # Run 1 loses the lowest level. Its two other levels still give a contrast.
    assert review.comparison.in_range_contrasts.tolist() == [8, 8]
    assert review.comparison.in_range_rms_ugal.iloc[1] == pytest.approx(
        1.496823, abs=5e-7, rel=0
    )


def test_independent_tie_score_and_permuted_covariance():
    import pandas as pd

    rows = read_vertical_ties(EXAMPLES / "makinen2010_table1.csv")
    rows.loc[6, "delta_g"] += 1
    covariance = pd.DataFrame(np.eye(9) + 0.1, index=rows.index, columns=rows.index)
    options = dict(station="Aboa", height_datum="marker", compare=True)
    with pytest.raises(ValueError, match="Nonclosing"):
        review_vertical_survey(rows, **options)
    base = review_vertical_survey(rows, tie_covariance=covariance, **options)
    changed = review_vertical_survey(
        rows.iloc[::-1], tie_covariance=covariance.iloc[::-1, ::-1], **options
    )
    assert base.comparison.contrasts.tolist() == [9, 9]
    np.testing.assert_allclose(
        base.comparison.rms_ugal, changed.comparison.rms_ugal, atol=1e-10, rtol=0
    )
    assert base.comparison.rms_ugal.iloc[1] == pytest.approx(
        np.sqrt(np.mean(base.predictions.error_ugal**2))
    )


@pytest.mark.parametrize("directed", [False, True])
def test_pipe_csv(tmp_path, directed):
    import os
    import subprocess
    import sys

    command = [
        sys.executable,
        "-c",
        "from gmeterpy.cli.vgfit import main; main()",
        "-i",
        "-",
        "-n",
        "Sochi",
    ]
    if directed:
        command.extend(["--json", "--compare"])
    result = subprocess.run(
        command,
        cwd=tmp_path,
        input=(EXAMPLES / "sochi.csv").read_bytes(),
        capture_output=True,
        check=True,
        env={**os.environ, "MPLBACKEND": "Agg"},
    )
    if directed:
        assert (
            b"Directed differences | least squares | equal level variance"
            in result.stdout
        )
        assert b"centred level RMS per contrast" in result.stdout
        assert (tmp_path / "stdin_vgg_fit.json").is_file()
    else:
        assert b"Historical floating-level least squares" in result.stderr
        assert (tmp_path / "Sochi_all.png").is_file()
        assert "Prediction table" in (tmp_path / "vg_Sochi_fit_all.txt").read_text()


def test_aligned_levels_and_large_survey():
    import matplotlib.pyplot as plt
    import pandas as pd

    rows = read_vertical_ties(EXAMPLES / "sochi.csv")
    survey = pd.concat(
        [rows.assign(runn=rows.runn + "-" + str(i)) for i in range(3)],
        ignore_index=True,
    )
    review = review_vertical_survey(
        survey, station="Sochi", height_datum="mark", omissions=False
    )
    figure = review.plot(highlight="1-0")
    profile, residual = figure.axes
    levels = profile.collections[1].get_offsets()
    np.testing.assert_allclose(
        levels[:, 1] - levels[0, 1], [0, -140.6, -299.9], atol=1e-10, rtol=0
    )
    assert len(residual.get_xticks()) <= 8
    assert residual.get_legend().get_texts()[0].get_text() == "Set 1-0"
    plt.close(figure)
