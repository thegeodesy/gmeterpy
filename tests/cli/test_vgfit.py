"""Regression checks for the vertical gradient fitting workflow."""

from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from gmeterpy.cli.vgfit.command import main
from gmeterpy.models.vgg import FloatingGravityFitResults

SOCHI_TIES = Path(__file__).resolve().parents[1] / "data/sochi.csv"
LOSO_SECTION = "Leave-one-set-out test:\n" + "*" * 23 + "\n"


def _expected_tie_table(source):
    data = pd.read_csv(source).dropna(axis="columns", how="all")
    data.insert(0, "Row", range(1, len(data) + 1))
    return data.to_string(index=False, na_rep="", float_format=str)


@pytest.mark.parametrize(
    ("station", "include_sensitivity"), [("", False), ("Sochi", True)]
)
def test_main_writes_station_outputs(
    tmp_path, monkeypatch, station, include_sensitivity
):
    monkeypatch.chdir(tmp_path)
    figures = plt.get_fignums()
    args = [str(SOCHI_TIES), "-n", station]
    review_note = "Checked heights and retained both sets."
    if include_sensitivity:
        args.extend(
            [
                "--loso-transfer",
                "0.270",
                "1.200",
                "--review-note",
                review_note,
            ]
        )
    main(args)

    assert plt.get_fignums() == figures
    assert plt.imread(tmp_path / "sochi_vgg_fit.png").size > 0
    report = (tmp_path / "sochi_vgg_fit.txt").read_text()
    assert report.splitlines()[0] == "Vertical gravity fit report"
    assert "Prediction table:" not in report
    transfer_model = report.split("Transfer model:\n", 1)[1]
    diagnostics = transfer_model.split(
        "Model behaviour (in domain, except transfer to 0 m)\n", 1
    )[1].split("\n\n", 1)[0]
    metrics = " ".join(diagnostics.split())
    assert metrics.startswith("Fitted height domain 0.258 to 1.293 m")
    assert "Max transfer uncertainty 1.227 uGal from 0.6459 to 1.293 m" in metrics
    assert (
        "Max transfer uncertainty to 0 m 2.278 uGal from 0.8284 m Fitted gradient"
        in metrics
    )
    assert "Fitted gradient range -345.7 to -322.4 uGal/m" in metrics
    assert "Reference secant gradient -334.1 uGal/m" in metrics
    assert "Largest departure from secant -3.012 uGal at 0.7755 m" in metrics
    data_section = report.split("Data:\n", 1)[1].split("\n\n", 1)[0]
    assert "Resid" not in data_section
    assert _expected_tie_table(SOCHI_TIES) in data_section
    assert "Influence diagnostics:" not in report
    summary = report.split("Fit summary:\n", 1)[1].split("\n\n", 1)[0]
    assert "Largest fitted residual" not in report
    assert f"Station {station or 'Unspecified'}" in " ".join(summary.split())
    assert "Excluded sets 0" in " ".join(summary.split())
    assert "0.258 to 1.293 m" not in summary
    assert "Inspection threshold" not in summary
    assert "gMeterPy version" in summary
    assert "Sum of squared residuals" not in summary
    assert "Full covariance matrix" not in report
    assert "Leave-one-set-out" not in summary
    if include_sensitivity:
        review = report.split(LOSO_SECTION, 1)[1].split("\n\nTransfer model:\n", 1)[0]
        assert "Review status" not in review
        assert f"Review note:\n************\n{review_note}\n\n" in report
        assert review.split("\n\n") == [
            "Omit each set in turn, refit, and compare the transfer.",
            "  Exclude a set only for a documented measurement problem!\n"
            "  Compare the transfer uncertainty with your measurement requirements.",
            "Transfer from 0.270 to 1.200 m\n"
            "Primary fit (all sets) gives -311.54 +/- 1.06 uGal",
            "Shift is the refitted transfer minus the primary transfer.\n"
            "Std. unc. is the refitted transfer uncertainty.\n"
            "Flag if |shift| > 1.06 uGal (primary transfer std. unc.)",
            "If omitted (uGal)\n"
            "Set  Shift  Std. unc.  Flagged\n"
            "1    -1.20       0.80     *\n"
            "2    -0.01       1.19\n"
            "3    +0.23       1.15\n"
            "4    +0.27       1.29\n"
            "5    +0.35       1.01\n"
            "6    +0.31       1.11\n"
            "7    -0.23       1.11\n"
            "8    +0.29       1.29",
            "If omitted: Set 1\n"
            "  Fitted height range    [0.258, 1.293] -> [0.261, 1.293] m\n"
            "  Transfer correction    -311.54 -> -312.74 uGal (-1.20 uGal)\n"
            "  Transfer uncertainty   1.06 -> 0.80 uGal (-0.26 uGal)",
        ]
    else:
        assert "Review note:\n" not in report
        assert LOSO_SECTION not in report


def test_leave_one_set_out_details_use_retained_sets(tmp_path):
    main(
        [
            str(SOCHI_TIES),
            "-o",
            str(tmp_path),
            "--no-plot",
            "--exclude-set",
            "1",
            "--exclude-reason",
            "1",
            "Reference height could not be verified.",
            "--leave-one-set-out",
        ]
    )

    report = (tmp_path / "sochi_vgg_fit.txt").read_text()
    diagnostics = report.split(LOSO_SECTION, 1)[1]
    assert "Transfer from 0.710 to 0.000 m (extrapolated)" in diagnostics
    assert "Primary fit (retained sets) gives +245.74 +/- 1.67 uGal" in diagnostics
    assert "Flag if |shift| > 1.67 uGal (primary transfer std. unc.)" in diagnostics
    assert "5 +1.22 1.07" in " ".join(diagnostics.split())
    assert "If omitted: Set 5 (largest shift)" in diagnostics
    assert "\n1    " not in diagnostics
    assert "Transfer correction    +245.74 -> +246.96 uGal" in diagnostics
    assert "Transfer uncertainty   1.67 -> 1.07 uGal" in diagnostics


def test_leave_one_set_out_shows_all_shifts(tmp_path):
    main([str(SOCHI_TIES), "-o", str(tmp_path), "--no-plot", "--leave-one-set-out"])
    report = (tmp_path / "sochi_vgg_fit.txt").read_text()
    assert "Flag if |shift| > 2.24 uGal (primary transfer std. unc.)\n" in report
    table = report.split("If omitted (uGal)\n", 1)[1]
    rows = [line.split() for line in table.split("\n\n", 1)[0].splitlines()[1:]]
    assert [row[0] for row in rows] == list("12345678")
    assert rows[0][1] == "+1.83"
    assert all(row[-1] != "*" for row in rows)
    details = [line for line in report.splitlines() if line.startswith("If omitted:")]
    assert "Tolerance met." not in report
    assert details == ["If omitted: Set 1 (largest shift)"]
    assert "held-out residual" not in report.lower()
    set_1_details = report.split(details[0] + "\n", 1)[1]
    assert set_1_details.startswith(
        "  Fitted height range    [0.258, 1.293] -> [0.261, 1.293] m\n"
    )


def test_leave_one_set_out_reports_unavailable_predictions(tmp_path):
    source = tmp_path / "ties.csv"
    source.write_text(
        "set_id,h1,h2,delta_g\nA,0,250,-75\nA,0,500,-148\nA,0,750,-224\nA,0,1000,-295\n"
    )
    main([str(source), "-o", str(tmp_path), "--leave-one-set-out", "--no-plot"])

    report = (tmp_path / "ties_vgg_fit.txt").read_text()
    check = report.split(LOSO_SECTION, 1)[1]
    assert "A -- --" in " ".join(check.split())
    assert "Test incomplete. Shifts available for 0 of 1 sets." in check
    assert "Set A: No measurement sets remain" in check
    assert "Tolerance met." not in check


def test_automatic_transfer_tolerance_requires_positive_uncertainty(tmp_path):
    source = tmp_path / "ties.csv"
    source.write_text(
        "set_id,h1,h2,delta_g\nA,0,500,0\nA,0,1000,0\nB,0,500,0\nB,0,1000,0\n"
    )
    main(
        [
            str(source),
            "-o",
            str(tmp_path),
            "-d",
            "1",
            "--leave-one-set-out",
            "--no-plot",
        ]
    )
    report = (tmp_path / "ties_vgg_fit.txt").read_text()
    assert "Automatic tolerance unavailable." in report
    assert "A +0.00 0.00 B +0.00 0.00" in " ".join(report.split())
    assert "Tolerance met." not in report


def test_leave_one_set_out_shows_transfer_details_for_flagged_set(tmp_path):
    source = tmp_path / "ties.csv"
    source.write_text(
        "set_id,h1,h2,delta_g\n"
        "A,0,1000,-250\nA,0,2000,-500\n"
        "B,0,1000,-299\nB,0,2000,-601\n"
        "C,0,1000,-301\nC,0,2000,-599\n"
        "D,0,1000,-300\nD,0,2000,-601\n"
    )
    main(
        [
            str(source),
            "-d",
            "1",
            "-o",
            str(tmp_path),
            "--leave-one-set-out",
            "--no-plot",
        ]
    )

    report = (tmp_path / "ties_vgg_fit.txt").read_text()
    check = report.split(LOSO_SECTION, 1)[1]
    assert "If omitted: Set A" in check
    details = check.split("If omitted: Set A\n", 1)[1].split("\n\n", 1)[0]
    correction, uncertainty = details.splitlines()
    assert correction.startswith("  Transfer correction")
    assert uncertainty.startswith("  Transfer uncertainty")


def test_set_diagnostics_include_requested_transfer_shift(tmp_path):
    main(
        [
            str(SOCHI_TIES),
            "-o",
            str(tmp_path),
            "--no-plot",
            "--exclude-set",
            "1",
            "--exclude-reason",
            "1",
            "Reference height could not be verified.",
            "--loso-transfer",
            "0.270",
            "1.200",
        ]
    )

    report = (tmp_path / "sochi_vgg_fit.txt").read_text()
    summary, diagnostics = report.split(LOSO_SECTION, 1)
    assert "Inspection threshold" not in summary
    assert "Transfer from 0.270 to 1.200 m" in diagnostics
    assert "5 +0.38" in " ".join(diagnostics.split())
    assert "If omitted: Set 5 (largest shift)" in diagnostics
    assert "Fitted height domain 0.261 to 1.293 m" in " ".join(report.split())
    assert "Optimization failed" not in report


def test_fit_with_mapped_columns_and_source_units(tmp_path, capsys):
    data = pd.read_csv(SOCHI_TIES).rename(
        columns={
            "runn": "set",
            "level_1": "lower",
            "level_2": "upper",
            "delta_g": "diff",
        }
    )
    data[["lower", "upper", "diff"]] /= 1000
    data.loc[0, "std"] = 0.001
    source = tmp_path / "ties.csv"
    data.to_csv(source, index=False)

    main(
        [
            "-i",
            str(source),
            "-o",
            str(tmp_path),
            "--columns",
            "set_id=set",
            "h1=lower",
            "h2=upper",
            "delta_g=diff",
            "--height-unit",
            "m",
            "--gravity-unit",
            "mGal",
        ]
    )

    plot_path = tmp_path / "ties_vgg_fit.png"
    report_path = tmp_path / "ties_vgg_fit.txt"
    assert plot_path.is_file()
    assert capsys.readouterr().out.splitlines() == [
        f"Wrote plot to {plot_path}",
        f"Wrote report to {report_path}",
    ]
    report = report_path.read_text()
    assert (
        "Input heights (lower, upper) in m. Gravity differences (diff) in mGal."
        in report
    )
    assert "Input source" not in report
    assert str(source) not in report
    assert "Input columns  set_id=set, h1=lower, h2=upper, delta_g=diff" in report
    assert LOSO_SECTION not in report
    assert "Largest departure from secant -3.012 uGal at 0.7755 m" in " ".join(
        report.split()
    )
    assert _expected_tie_table(source) in report


def test_optional_covariance_appendix(tmp_path):
    main(
        [
            str(SOCHI_TIES),
            "-o",
            str(tmp_path),
            "--no-plot",
            "--full-covariance",
        ]
    )
    report = (tmp_path / "sochi_vgg_fit.txt").read_text()
    assert LOSO_SECTION not in report
    assert report.index("Full covariance matrix") > report.index("Data:\n")


def test_exclude_sets_from_cli_preserves_input(tmp_path):
    source = tmp_path / "ties.csv"
    original = SOCHI_TIES.read_bytes()
    source.write_bytes(original)
    main(
        [
            "-i",
            str(source),
            "-o",
            str(tmp_path),
            "--leave-one-set-out",
            "--exclude-set",
            "1",
            "--exclude-set",
            "5",
            "--exclude-reason",
            "1",
            "Reference height could not be verified.",
            "--exclude-reason",
            "5",
            "Instrument malfunction.",
        ]
    )

    assert source.read_bytes() == original
    report = (tmp_path / "ties_vgg_fit.txt").read_text()
    _, diagnostics = report.split(LOSO_SECTION, 1)
    summary = report.split("Fit summary:\n", 1)[1].split("\n\n", 1)[0]
    assert "Excluded sets 2" in " ".join(summary.split())
    assert summary.splitlines()[-2:] == [
        "  Set 1: Reference height could not be verified.",
        "  Set 5: Instrument malfunction.",
    ]
    assert "Data used 6 ties in 6 sets" in " ".join(summary.split())
    data = diagnostics.split("\nData:\n", 1)[1]
    assert "2 +1.17 0.60 *" in " ".join(diagnostics.split())
    assert "If omitted: Set 2" in diagnostics
    assert "Original input ties, including excluded sets." in data
    assert _expected_tie_table(source) in data


def test_leave_one_set_out_uses_primary_fit_after_quality_control(tmp_path):
    source = tmp_path / "ties.csv"
    source.write_text(
        "set_id,h1,h2,delta_g\n"
        "A,0,250,-75\nA,0,500,-148\n"
        "B,0,750,-224\nB,0,1000,-295\n"
        "C,0,500,-150\nC,10,500,-147\n"
    )
    main(
        [
            str(source),
            "-o",
            str(tmp_path),
            "-d",
            "1",
            "--exclude-set",
            "C",
            "--exclude-reason",
            "C",
            "Conflicting reference heights.",
            "--leave-one-set-out",
            "--no-plot",
        ]
    )
    report = (tmp_path / "ties_vgg_fit.txt").read_text()
    assert "Set C: Conflicting reference heights." in report
    assert "If omitted (uGal)" in report
    assert "Test incomplete" not in report


def test_excluding_from_primary_fit_requires_reason(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main([str(SOCHI_TIES), "-o", str(tmp_path), "--exclude-set", "1"])

    assert error.value.code == 2
    assert (
        "--exclude-set '1' requires --exclude-reason 1 TEXT" in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "options",
    [
        ("--auto-exclude",),
        ("--try-exclude-set", "1"),
        ("--subtract-gradient", "-300"),
        ("--auto-limits",),
        ("--xlim", "-20", "50"),
        ("--ylim", "0", "2"),
        ("--transfer-tolerance", "1"),
    ],
)
def test_cli_rejects_removed_options(tmp_path, capsys, options):
    with pytest.raises(SystemExit) as error:
        main([str(SOCHI_TIES), "-o", str(tmp_path), *options])

    assert error.value.code == 2
    assert f"unrecognized arguments: {options[0]}" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_exclusion_reason_requires_a_manual_exclusion(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main([str(SOCHI_TIES), "-o", str(tmp_path), "--exclude-reason", "1", "Reason"])

    assert error.value.code == 2
    assert (
        "--exclude-reason for '1' requires --exclude-set '1'" in capsys.readouterr().err
    )
    assert not list(tmp_path.iterdir())


def test_plot_options(tmp_path, monkeypatch):
    plot = FloatingGravityFitResults.plot
    figures = []

    def capture_plot(result, *args, **kwargs):
        assert kwargs["h_ref"] == 0.8
        figure = plot(result, *args, **kwargs)
        figures.append(figure)
        return figure

    monkeypatch.setattr(FloatingGravityFitResults, "plot", capture_plot)
    main(
        [
            "-i",
            str(SOCHI_TIES),
            "-n",
            "Sochi",
            "-o",
            str(tmp_path),
            "--h-ref",
            "0.8",
            "--leave-one-set-out",
            "--highlight-set",
            "2",
        ]
    )

    ax = figures[0].axes[0]
    assert ax.get_xlim() == (-10, 10)
    assert ax.get_ylim() == (0, 1.4)
    extrapolated = next(
        line for line in ax.lines if line.get_label() == "Extrapolated fit"
    )
    assert extrapolated.get_ydata()[0] == pytest.approx(0)
    assert extrapolated.get_ydata()[-1] == pytest.approx(1.4)
    assert "-337.4" in ax.get_title()
    set_one, set_two = ax.lines[:2]
    assert set_two.get_alpha() > set_one.get_alpha()
    assert set_two.get_zorder() > set_one.get_zorder()
    assert figures[0].texts[0].get_text() == "Sochi · Set 2"
    assert len(figures[0].axes) == 1
    assert (tmp_path / "sochi_vgg_fit.png").is_file()
    assert (
        "Transfer from 0.800 to 0.000 m" in (tmp_path / "sochi_vgg_fit.txt").read_text()
    )
    assert not plt.fignum_exists(figures[0].number)


def test_stdin_input(tmp_path, monkeypatch):
    stream = StringIO(SOCHI_TIES.read_text())
    monkeypatch.setattr("sys.stdin", stream)
    main(["-", "-o", str(tmp_path)])
    assert not stream.closed
    assert (tmp_path / "vgg_fit.png").is_file()
    report = (tmp_path / "vgg_fit.txt").read_text()
    assert "Input source" not in report


def test_overwrite_requires_an_explicit_option(tmp_path, capsys):
    report = tmp_path / "sochi_vgg_fit.txt"
    report.write_text("First fit")
    plot = tmp_path / "sochi_vgg_fit.png"
    args = [str(SOCHI_TIES), "-o", str(tmp_path)]

    with pytest.raises(SystemExit) as error:
        main(args)

    assert error.value.code == 2
    assert "--overwrite" in capsys.readouterr().err
    assert report.read_text() == "First fit"
    assert not plot.exists()

    main([*args, "--overwrite"])
    assert "Fit summary:" in report.read_text()
    assert plot.is_file()


def test_no_plot_writes_only_the_report(tmp_path, monkeypatch, capsys):
    plot = tmp_path / "sochi_vgg_fit.png"
    plot.write_bytes(b"First fit")

    def unexpected_plot(*args, **kwargs):
        pytest.fail("--no-plot tried to create a figure")

    monkeypatch.setattr(FloatingGravityFitResults, "plot", unexpected_plot)
    main([str(SOCHI_TIES), "-o", str(tmp_path), "--no-plot"])

    report = tmp_path / "sochi_vgg_fit.txt"
    assert report.is_file()
    assert plot.read_bytes() == b"First fit"
    assert capsys.readouterr().out.strip() == f"Wrote report to {report}"


def test_missing_input_file(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(["-i", str(tmp_path / "missing.csv")])
    assert error.value.code == 2
    assert "missing.csv" in capsys.readouterr().err


def test_invalid_number_names_the_input_column_and_row(tmp_path, capsys):
    source = tmp_path / "ties.csv"
    source.write_text("set_id,h1,h2,gravity_diff\n1,0,500,-150\n1,0,1000,abc\n")
    with pytest.raises(SystemExit) as error:
        main([str(source), "--columns", "delta_g=gravity_diff"])

    assert error.value.code == 2
    assert "'gravity_diff' requires a finite number in data row 2. Found 'abc'." in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "Supply an input FILE"),
        (["one.csv", "-i", "two.csv"], "Supply the input as FILE or with --input"),
    ],
)
def test_requires_one_input(args, message, capsys):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_command_preserves_existing_figures(tmp_path):
    existing = plt.figure()
    figures = plt.get_fignums()
    try:
        main(["-i", str(SOCHI_TIES), "-o", str(tmp_path)])
        assert plt.get_fignums() == figures
    finally:
        plt.close(existing)


def test_command_closes_figure_when_saving_fails(tmp_path):
    figures = plt.get_fignums()
    with pytest.raises(FileNotFoundError):
        main(["-i", str(SOCHI_TIES), "-o", str(tmp_path / "missing")])
    assert plt.get_fignums() == figures


@pytest.mark.parametrize("base_mm, expected_gradient", [(0, -288), (1000, -276)])
def test_automatic_detrending(tmp_path, monkeypatch, base_mm, expected_gradient):
    h1 = base_mm / 1000
    h2 = np.array([0.5, 1, 1.5]) + h1
    data = pd.DataFrame(
        {
            "runn": [1, 1, 1],
            "level_1": [base_mm] * 3,
            "level_2": h2 * 1000,
            "delta_g": -300 * (h2 - h1) + 12 * (h2**2 - h1**2),
        }
    )
    data = pd.concat([data, data.assign(runn=2)], ignore_index=True)
    source = tmp_path / "ties.csv"
    data.to_csv(source, index=False)
    plot = FloatingGravityFitResults.plot
    titles = []

    def capture_plot(result, *args, **kwargs):
        figure = plot(result, *args, **kwargs)
        titles.append(figure.axes[0].get_title())
        return figure

    monkeypatch.setattr(FloatingGravityFitResults, "plot", capture_plot)
    with np.errstate(divide="raise", invalid="raise"):
        main(["-i", str(source), "-o", str(tmp_path)])
    assert f"{expected_gradient:.1f}" in titles[0]
