"""Regression checks for the vertical gradient fitting workflow."""

import hashlib
import json
import re
import shlex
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
    args = [str(SOCHI_TIES), "--station", station]
    if include_sensitivity:
        args.append("--leave-one-set-out")
    main(args)

    assert plt.get_fignums() == figures
    assert plt.imread(tmp_path / "sochi_vgg_fit.png").size > 0
    report = (tmp_path / "sochi_vgg_fit.txt").read_text()
    assert report.splitlines()[0] == "Vertical gravity fit report"
    assert "Prediction table:" not in report
    transfer_model = report.split("Transfer model:\n", 1)[1]
    diagnostics = transfer_model.split(
        "Model behaviour (in domain, except transfer to 0.000 m)\n", 1
    )[1].split("\n\n", 1)[0]
    metrics = " ".join(diagnostics.split())
    assert metrics.startswith("Fitted height domain 0.258 to 1.293 m")
    assert "Max transfer uncertainty 1.227 uGal from 0.646 to 1.293 m" in metrics
    assert (
        "Max transfer uncertainty to 0.000 m 2.278 uGal from 0.828 m Fitted gradient"
        in metrics
    )
    assert "Fitted gradient range -345.7 to -322.4 uGal/m" in metrics
    assert "Reference gradient -334.1 uGal/m" in metrics
    assert re.search(
        r"Largest departure from secant -3\.012 uGal at 0\.77[56] m", metrics
    )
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
    assert (
        report.index("Full fit:\n")
        < report.index("Full covariance matrix")
        < report.index("Data:\n")
    )
    assert "Leave-one-set-out" not in summary
    if include_sensitivity:
        review = report.split(LOSO_SECTION, 1)[1].split("\n\nTransfer model:\n", 1)[0]
        assert "Review status" not in review
        assert review.split("\n\n") == [
            "Omit each set in turn, refit, and compare the transfer.",
            "Exclude a set only for a documented measurement problem!\n"
            "Compare the transfer uncertainty with your measurement requirements.",
            "Transfers from [0.258, 1.293] m to 0.000 m (extrapolated)",
            "Shift is the refitted transfer minus the primary transfer.\n"
            "Primary u and Refit u are the transfer standard uncertainties.\n"
            "Each row shows the height where |shift| / primary std. unc. is largest.\n"
            "Flag if the ratio exceeds 1.",
            "If omitted (uGal)\n"
            "Set  From (m)  Shift  Primary u  Refit u  Ratio  Flagged\n"
            "1       1.293  +2.05       1.80     1.38   1.14     *\n"
            "2       0.976  +0.02       2.22     2.67   0.01\n"
            "3       0.972  -0.76       2.22     2.58   0.34\n"
            "4       1.293  -0.35       1.80     2.08   0.20\n"
            "5       0.258  +0.70       1.22     1.23   0.58\n"
            "6       0.971  -1.05       2.22     2.50   0.47\n"
            "7       0.258  -0.45       1.22     1.35   0.37\n"
            "8       1.293  -0.37       1.80     2.08   0.21",
            "Maximum uncertainties use the primary height range for both fits.",
            "If omitted: Set 1\n"
            "  Fitted height range    [0.258, 1.293] -> [0.261, 1.293] m\n"
            "  Max unc. within range  1.23 -> 0.88 uGal\n"
            "  Max unc. to 0.000 m    2.28 -> 1.71 uGal",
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
            "--exclude-set",
            "1",
            "--leave-one-set-out",
        ]
    )

    report = (tmp_path / "sochi_vgg_fit.txt").read_text()
    diagnostics = report.split(LOSO_SECTION, 1)[1]
    assert "Transfers from [0.261, 1.293] m to 0.000 m (extrapolated)" in diagnostics
    assert "5 0.261 +0.78 0.91 0.60 0.85" in " ".join(diagnostics.split())
    assert "If omitted: Set 5 (largest ratio)" in diagnostics
    assert "\n1    " not in diagnostics
    assert "Fitted height range    [0.261, 1.293] m" in diagnostics
    assert "Max unc. within range" in diagnostics
    assert "Max unc. to 0.000 m" in diagnostics


def test_leave_one_set_out_shows_all_shifts(tmp_path):
    main([str(SOCHI_TIES), "-o", str(tmp_path), "--leave-one-set-out"])
    report = (tmp_path / "sochi_vgg_fit.txt").read_text()
    assert "Flag if the ratio exceeds 1.\n" in report
    table = report.split("If omitted (uGal)\n", 1)[1]
    rows = [line.split() for line in table.split("\n\n", 1)[0].splitlines()[1:]]
    assert [row[0] for row in rows] == list("12345678")
    assert rows[0][1:] == ["1.293", "+2.05", "1.80", "1.38", "1.14", "*"]
    assert all(row[-1] != "*" for row in rows[1:])
    details = [line for line in report.splitlines() if line.startswith("If omitted:")]
    assert "Tolerance met." not in report
    assert details == ["If omitted: Set 1"]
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
    main([str(source), "-o", str(tmp_path), "--leave-one-set-out"])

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
        ]
    )
    report = (tmp_path / "ties_vgg_fit.txt").read_text()
    assert "Automatic tolerance unavailable." in report
    assert "A 0.000 +0.00 0.00 0.00 -- B 0.000 +0.00 0.00 0.00 --" in " ".join(
        report.split()
    )
    assert "Tolerance met." not in report


def test_leave_one_set_out_shows_transfer_details_for_flagged_set(tmp_path):
    source = tmp_path / "ties.csv"
    source.write_text(
        "set_id,h1,h2,delta_g\n"
        "A,0,1000,-250\nA,0,2000,-500\n"
        "B,500,1500,-299\nB,500,2500,-601\n"
        "C,500,1500,-301\nC,500,2500,-599\n"
        "D,500,1500,-300\nD,500,2500,-601\n"
    )
    main(
        [
            str(source),
            "-d",
            "1",
            "-o",
            str(tmp_path),
            "--leave-one-set-out",
        ]
    )

    report = (tmp_path / "ties_vgg_fit.txt").read_text()
    check = report.split(LOSO_SECTION, 1)[1]
    assert "If omitted: Set A" in check
    details = check.split("If omitted: Set A\n", 1)[1].split("\n\n", 1)[0]
    height_range, within_range, to_zero = details.splitlines()
    assert "[0.000, 2.500] -> [0.500, 2.500] m" in height_range
    assert "(transfer extrapolated after omission)" in height_range
    # The maxima are equal for this linear fit only if both search the primary range.
    assert within_range.removeprefix("  Max unc. within range").strip() == (
        to_zero.removeprefix("  Max unc. to 0.000 m").strip()
    )


def test_set_diagnostics_are_independent_of_plot_reference(tmp_path):
    main(
        [
            str(SOCHI_TIES),
            "-o",
            str(tmp_path),
            "--exclude-set",
            "1",
            "--leave-one-set-out",
            "--reference-height",
            "0.270",
        ]
    )

    report = (tmp_path / "sochi_vgg_fit.txt").read_text()
    summary, diagnostics = report.split(LOSO_SECTION, 1)
    assert "Inspection threshold" not in summary
    assert "Transfers from [0.261, 1.293] m to 0.000 m" in diagnostics
    assert "5 0.261 +0.78" in " ".join(diagnostics.split())
    assert "If omitted: Set 5 (largest ratio)" in diagnostics
    assert "Fitted height domain 0.261 to 1.293 m" in " ".join(report.split())
    assert "Optimization failed" not in report


@pytest.mark.parametrize(
    ("positions", "message"),
    [
        ("0 2 3 4", "between 1 and 4"),
        ("1 2 3 5", "between 1 and 4"),
        ("1 2 2 4", "different CSV column"),
        ("1 2 3", "expected 4 arguments"),
        ("1 2 3 diff", "invalid int value"),
    ],
)
def test_invalid_column_positions(tmp_path, capsys, positions, message):
    source = tmp_path / "ties.csv"
    source.write_text("set_id,h1,h2,delta_g\n1,0,500,-150\n")
    with pytest.raises(SystemExit) as error:
        main([str(source), "-c", *positions.split()])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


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
            str(source),
            "-o",
            str(tmp_path),
            "-c",
            "5",
            "6",
            "7",
            "8",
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
    assert "Input units  heights=m, gravity=mGal" in report
    assert "Input source" not in report
    assert str(source) not in report
    assert "Input columns  set_id=set, h1=lower, h2=upper, delta_g=diff" in report
    assert LOSO_SECTION not in report
    assert re.search(
        r"Largest departure from secant -3\.012 uGal at 0\.77[56] m",
        " ".join(report.split()),
    )
    assert _expected_tie_table(source) in report


def test_no_full_fit_omits_parameters_and_regression_covariance(tmp_path):
    main(
        [
            str(SOCHI_TIES),
            "-o",
            str(tmp_path),
            "--no-full-fit",
        ]
    )
    report = (tmp_path / "sochi_vgg_fit.txt").read_text()
    assert "Full fit:" not in report
    assert "Full covariance matrix" not in report
    assert "Full-precision coefficients and covariance" in report
    assert "Data:\n" in report


def test_exclude_sets_from_cli_preserves_input(tmp_path):
    source = tmp_path / "ties.csv"
    original = SOCHI_TIES.read_bytes()
    source.write_bytes(original)
    main(
        [
            str(source),
            "-o",
            str(tmp_path),
            "--leave-one-set-out",
            "--exclude-set",
            "1",
            "--exclude-set",
            "5",
        ]
    )

    assert source.read_bytes() == original
    report = (tmp_path / "ties_vgg_fit.txt").read_text()
    _, diagnostics = report.split(LOSO_SECTION, 1)
    summary = report.split("Fit summary:\n", 1)[1].split("\n\n", 1)[0]
    assert " ".join(summary.splitlines()[-1].split()) == "Excluded sets 2 (1, 5)"
    assert "Data used 6 ties in 6 sets" in " ".join(summary.split())
    data = diagnostics.split("\nData:\n", 1)[1]
    assert "2 0.976 +1.16 1.04 0.58 1.11 *" in " ".join(diagnostics.split())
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
            "--leave-one-set-out",
        ]
    )
    report = (tmp_path / "ties_vgg_fit.txt").read_text()
    assert "Excluded sets 1 (C)" in " ".join(report.split())
    assert "If omitted (uGal)" in report
    assert "Test incomplete" not in report


@pytest.mark.parametrize(
    "options",
    [
        ("--auto-exclude",),
        ("--try-exclude-set", "1"),
        ("--subtract-gradient", "-300"),
        ("--transfer-tolerance", "1"),
        ("--full-covariance",),
        ("--loso-transfer", "0.270", "1.200"),
        ("--exclude-reason", "1", "Reason"),
        ("--review-note", "Review note"),
        ("-i", "old-input.csv"),
        ("--input", "old-input.csv"),
        ("--no-plot",),
    ],
)
def test_cli_rejects_removed_options(tmp_path, capsys, options):
    with pytest.raises(SystemExit) as error:
        main([str(SOCHI_TIES), "-o", str(tmp_path), *options])

    assert error.value.code == 2
    assert f"unrecognized arguments: {options[0]}" in capsys.readouterr().err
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
            str(SOCHI_TIES),
            "-n",
            "Sochi",
            "-o",
            str(tmp_path),
            "--reference-height",
            "0.8",
            "--leave-one-set-out",
            "--highlight-set",
            "2",
            "--show-legend",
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
    legend = ax.get_legend()
    bounds = legend.get_window_extent()
    assert ax.bbox.contains(bounds.x0, bounds.y0)
    assert ax.bbox.contains(bounds.x1, bounds.y1)
    labels = {label.get_text(): label for label in legend.get_texts()}
    assert set(labels) == set("12345678")
    assert legend.get_lines()[1].get_marker() == set_two.get_marker()
    assert legend.get_lines()[1].get_color() == set_two.get_color()
    assert not ax.texts
    assert labels["2"].get_fontweight() == "bold"
    assert (tmp_path / "sochi_vgg_fit.png").is_file()
    assert (
        "Transfers from [0.258, 1.293] m to 0.000 m"
        in (tmp_path / "sochi_vgg_fit.txt").read_text()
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


def test_missing_input_file(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path / "missing.csv")])
    assert error.value.code == 2
    assert "missing.csv" in capsys.readouterr().err


def test_invalid_number_names_the_input_column_and_row(tmp_path, capsys):
    source = tmp_path / "ties.csv"
    source.write_text("set_id,h1,h2,gravity_diff\n1,0,500,-150\n1,0,1000,abc\n")
    with pytest.raises(SystemExit) as error:
        main([str(source), "--columns", "1", "2", "3", "4"])

    assert error.value.code == 2
    assert "'gravity_diff' requires a finite number in data row 2. Found 'abc'." in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "the following arguments are required: FILE"),
        (["one.csv", "two.csv"], "unrecognized arguments: two.csv"),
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
        main([str(SOCHI_TIES), "-o", str(tmp_path)])
        assert plt.get_fignums() == figures
    finally:
        plt.close(existing)


def test_command_closes_figure_when_saving_fails(tmp_path, monkeypatch):
    def fail_save(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(plt.Figure, "savefig", fail_save)
    figures = plt.get_fignums()
    with pytest.raises(SystemExit) as error:
        main([str(SOCHI_TIES), "-o", str(tmp_path)])
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())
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
        main([str(source), "-o", str(tmp_path)])
    assert f"{expected_gradient:.1f}" in titles[0]


def test_campaign_and_tie_columns_with_runn(tmp_path):
    source = tmp_path / "field.csv"
    source.write_text(
        "campaign_id,runn,tie_id,h1,h2,delta_g\n"
        "01,1,007,0,500,-149\n01,1,007,0,1000,-290\n"
        "02,1,,0,500,-148\n02,1,02,0,1000,-291\n"
        "02,2,01,0,500,-150\n02,2,02,0,1000,-292\n"
    )
    main(
        [
            str(source),
            "-o",
            str(tmp_path),
            "--exclude-set",
            "02/2",
            "--leave-one-set-out",
            "-d",
            "1",
        ]
    )
    report = (tmp_path / "field_vgg_fit.txt").read_text()
    assert "4 ties in 2 sets across 2 campaigns" in report
    assert "1 (02/2)" in report
    assert "campaign_id" in report and "tie_id" in report
    assert report.split("Data:\n", 1)[1].count("007") == 2
    assert "01/1" in report and "02/1" in report


MAKINEN = Path(__file__).resolve().parents[2] / "examples/vgfit/makinen2010_table1.csv"


def test_descriptive_headers_and_terminal_diagnostics(tmp_path, capsys):
    output = tmp_path / "nested" / "results"
    main([str(MAKINEN), "-o", str(output), "-v", "--leave-one-set-out"])
    captured = capsys.readouterr()
    assert "h1=lower_height_m" in captured.err
    assert "heights=m, gravity=uGal" in captured.err
    assert "9 ties, 5 sets, 3 campaigns" in captured.err
    assert "7 differences" in captured.err
    assert "2.56 uGal" in captured.err
    assert "Max |shift|/u" in captured.err
    assert captured.err.index("2000/3") < captured.err.index("2004/5")
    assert (output / "makinen2010_table1_vgg_fit.png").is_file()
    report = output / "makinen2010_table1_vgg_fit.txt"
    detected = report.read_text().split("Transfer model:")[1]
    main(
        [
            str(MAKINEN),
            "-o",
            str(output),
            "-q",
            "--overwrite",
            "--leave-one-set-out",
            "-c",
            "1",
            "4",
            "5",
            "6",
            "--height-unit",
            "m",
            "--gravity-unit",
            "uGal",
        ]
    )
    assert capsys.readouterr() == ("", "")
    assert report.read_text().split("Transfer model:")[1] == detected


def test_cli_aliases(tmp_path, capsys):
    main(
        [
            str(MAKINEN),
            "-o",
            str(tmp_path),
            "-x",
            "2004/4",
            "--legend",
            "--highlight",
            "2004/5",
            "-r",
            "0.8",
        ]
    )
    assert "Excluded       2004/4" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("headers", "message"),
    [
        ("lower_height_m,lower_height_mm,upper_height_m", "Ambiguous columns"),
        ("lower_height_m,upper_height_mm", "Height units differ"),
        ("lower,upper", "Use -c SET H1 H2 DG"),
    ],
)
def test_input_errors_without_usage(tmp_path, capsys, headers, message):
    source = tmp_path / "ties.csv"
    source.write_text(f"set_id,{headers},delta_g\n1,2,3,4\n")
    with pytest.raises(SystemExit) as error:
        main([str(source), "-o", str(tmp_path)])
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert message in stderr
    assert "usage:" not in stderr


def test_terminal_transfers(tmp_path, capsys):
    output = tmp_path / "unused"
    main(
        [
            str(MAKINEN),
            "-o",
            str(output),
            "--summary-only",
            "--transfer",
            "0.710",
            "0",
            "--transfer",
            "0.2",
            "0.8",
            "--leave-one-set-out",
        ]
    )
    captured = capsys.readouterr()
    assert not captured.out
    assert not output.exists()
    assert "0.047 to 1.311 m" in captured.err
    assert re.search(r"\+304\.79\s+2\.02  Warning: extrapolation", captured.err)
    assert re.search(r"-254\.65\s+1\.07", captured.err)
    assert captured.err.count("extrapolation") == 1
    assert "No transfer ratios exceed 1" in captured.err
    assert "\033" not in captured.err


@pytest.mark.parametrize("mode", ["--check", "--summary-only"])
def test_file_free_modes_ignore_collisions(tmp_path, capsys, mode):
    existing = tmp_path / "makinen2010_table1_vgg_fit.txt"
    existing.write_text("original")
    main([str(MAKINEN), "-o", str(tmp_path), mode])
    captured = capsys.readouterr()
    assert not captured.out
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_text() == "original"
    if mode == "--check":
        assert "Validation passed" in captured.err
        assert "lower_height_m" in captured.err


def test_check_rejects_inconsistent_loop(tmp_path, capsys):
    data = pd.read_csv(MAKINEN)
    data.loc[5, "gravity_difference_ugal"] += 1
    source = tmp_path / "bad.csv"
    data.to_csv(source, index=False)
    with pytest.raises(SystemExit) as error:
        main([str(source), "-o", str(tmp_path), "--check", "-q"])
    assert error.value.code == 2
    assert "2004/4" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [source]


def test_custom_output_name(tmp_path, capsys):
    args = [
        str(MAKINEN),
        "-o",
        str(tmp_path),
        "--name",
        "reviewed",
        "--transfer",
        "0.2",
        "0.8",
    ]
    main(args)
    assert {p.name for p in tmp_path.iterdir()} == {"reviewed.txt", "reviewed.png"}
    assert "Gravity transfers" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(args)
    assert "--overwrite" in capsys.readouterr().err


@pytest.mark.parametrize(
    "options",
    [
        ["--name", "../outside"],
        ["--name", ""],
        ["--transfer", "nan", "0"],
        ["--transfer", "1", "1"],
        ["--check", "--transfer", "0", "1"],
    ],
)
def test_invalid_review_options(tmp_path, options):
    with pytest.raises(SystemExit) as error:
        main([str(MAKINEN), "-o", str(tmp_path), *options])
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


def test_json_comparison_and_diagnostics(tmp_path, capsys):
    main(
        [
            str(MAKINEN),
            "-o",
            str(tmp_path),
            "--summary-only",
            "--json",
            "--compare",
            "1",
            "2",
            "3",
            "7",
            "--transfer",
            "0.71",
            "0",
            "--leave-one-set-out",
        ]
    )
    captured = capsys.readouterr()
    assert not captured.err
    payload = json.loads(captured.out)
    assert payload["degree"] == 2
    assert payload["independent_differences"] == 7
    assert payload["outputs"] == []
    assert not list(tmp_path.iterdir())
    assert payload["coefficients"] == pytest.approx([0, -441.19066147, 16.77901774])
    assert np.sqrt(np.diag(payload["covariance"])) == pytest.approx(
        payload["coefficient_standard_uncertainties"]
    )
    assert payload["transfers"][0]["extrapolated"]
    assert len(payload["leave_one_set_out"]) == 5
    rows = payload["comparison"]
    assert [r["residual_df"] for r in rows] == [6, 5, 4, None]
    assert [r["aicc"] for r in rows[:3]] == pytest.approx(
        [45.896754, 44.663479, 50.962967]
    )
    assert rows[3]["aicc"] is None
    assert "error" in rows[3]


def test_compare_after_exclusion(capsys):
    main([str(MAKINEN), "--summary-only", "-x", "2004/4", "--compare", "1", "2", "3"])
    summary = capsys.readouterr().err
    assert "Model comparison" in summary
    assert re.search(r"3\s+[0-9.]+\s+2\s+--", summary)


@pytest.mark.parametrize("extension", ["pdf", "svg"])
def test_vector_export(tmp_path, capsys, monkeypatch, extension):
    original = FloatingGravityFitResults.plot
    figures = []

    def capture(result, *args, **kwargs):
        figure = original(result, *args, **kwargs)
        figures.append(figure)
        return figure

    monkeypatch.setattr(FloatingGravityFitResults, "plot", capture)
    main(
        [
            str(MAKINEN),
            "-o",
            str(tmp_path),
            "--format",
            extension,
            "--auto-limits",
            "--highlight",
            "2004/4",
            "--highlight",
            "2004/5",
            "--legend",
            "--json",
        ]
    )
    plot = tmp_path / f"makinen2010_table1_vgg_fit.{extension}"
    assert (b"%PDF" if extension == "pdf" else b"<svg") in plot.read_bytes()[:500]
    assert str(plot) in json.loads(capsys.readouterr().out)["outputs"]
    axes = figures[0].axes[0]
    assert axes.get_autoscalex_on() and axes.get_autoscaley_on()
    assert {
        t.get_text()
        for t in axes.get_legend().get_texts()
        if t.get_fontweight() == "bold"
    } == {"2004/4", "2004/5"}


def test_manual_limits_warn_on_clipping(tmp_path, capsys):
    main([str(MAKINEN), "-o", str(tmp_path), "--xlim", "-1", "1", "--ylim", "0", "1"])
    assert "outside plot limits" in capsys.readouterr().err


@pytest.mark.parametrize(
    "options",
    [
        ["--xlim", "1", "1"],
        ["--ylim", "nan", "1"],
        ["--compare", "0"],
        ["--quiet", "--json"],
    ],
)
def test_invalid_output_options(tmp_path, options):
    with pytest.raises(SystemExit) as error:
        main([str(MAKINEN), "-o", str(tmp_path), *options])
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


def test_gradient_and_set_review(tmp_path, capsys):
    main(
        [
            str(MAKINEN),
            "-o",
            str(tmp_path),
            "--json",
            "--gradient",
            "0",
            "0.71",
            "--mean-gradient",
            "0.2",
            "1.2",
            "--sets",
            "--leave-one-set-out",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["gradients"][0]["extrapolated"]
    assert not payload["gradients"][1]["extrapolated"]
    assert payload["gradients"][1] == payload["reference_gradient"]
    assert payload["gradients"][1]["gradient_ugal_per_m"] == pytest.approx(
        -417.364, abs=0.001
    )
    assert payload["gradients"][1]["standard_uncertainty_ugal_per_m"] == pytest.approx(
        1.883, abs=0.001
    )
    mean = payload["mean_gradients"][0]
    assert mean["gradient_ugal_per_m"] == pytest.approx(-417.7, abs=0.001)
    assert mean["standard_uncertainty_ugal_per_m"] == pytest.approx(1.824, abs=0.001)
    sets = {r["set_id"]: r for r in payload["set_summary"]}
    assert sets["1994/1"]["ties"] == 1
    assert sets["1994/1"]["levels"] == 2
    assert sets["2004/4"]["ties"] == sets["2004/4"]["levels"] == 3
    assert sets["2004/4"]["rms_residual_ugal"] == pytest.approx(1.143, abs=0.001)
    assert sets["2004/4"]["transfer_ratio"] == pytest.approx(0.60, abs=0.005)
    report = (tmp_path / "makinen2010_table1_vgg_fit.txt").read_text()
    assert "Mean gradients" in report and "Measurement sets" in report
    assert "-417.364 +/- 1.883" in report
    assert hashlib.sha256(MAKINEN.read_bytes()).hexdigest() in report


def test_replay_portable_and_exclusions(tmp_path, capsys, monkeypatch):
    source = tmp_path / "field ties.csv"
    source.write_bytes(MAKINEN.read_bytes().replace(b"\n", b"\r\n"))
    main(
        [
            str(source),
            "--summary-only",
            "--json",
            "--sets",
            "-x",
            "2004/4",
            "-n",
            "A 'station'",
            "-o",
            str(tmp_path),
            "--overwrite",
            "-r",
            "0.5",
            "--gradient",
            "0.5",
            "--transfer",
            "0",
            "1",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["set_summary"]) == 4
    assert all(row["set_id"] != "2004/4" for row in payload["set_summary"])
    meta = payload["provenance"]
    assert meta["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert meta["columns"]["h1"] == "lower_height_m"
    assert meta["height_unit"] == "m"
    assert meta["excluded_sets"] == ["2004/4"]
    assert meta["reference_height_m"] == 0.5
    assert str(tmp_path) not in meta["command"]
    assert "--overwrite" not in meta["command"]
    monkeypatch.chdir(tmp_path)
    main(shlex.split(meta["command"])[1:])
    replay = json.loads(capsys.readouterr().out)
    assert replay == {**payload, "source": source.name}


def test_stdin_checksum(monkeypatch, capsys):
    text = SOCHI_TIES.read_text()
    monkeypatch.setattr("sys.stdin", StringIO(text))
    main(["-", "--summary-only", "--json"])
    meta = json.loads(capsys.readouterr().out)["provenance"]
    assert meta["input"] == "-"
    assert meta["sha256"] == hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize(
    "options",
    [
        ["--gradient", "nan"],
        ["--mean-gradient", "1", "1"],
        ["--mean-gradient", "0", "inf"],
        ["--check", "--gradient", "0"],
    ],
)
def test_invalid_gradients(tmp_path, options):
    with pytest.raises(SystemExit) as error:
        main([str(MAKINEN), "-o", str(tmp_path), *options])
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


def test_short_options_and_default_comparison(capsys):
    main(
        [
            str(MAKINEN),
            "-s",
            "--json",
            "--compare",
            "--loso",
            "--ref",
            "0.5",
            "--hu",
            "m",
            "--gu",
            "uGal",
            "--auto",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert [row["degree"] for row in payload["comparison"]] == [1, 2, 3]
    assert len(payload["leave_one_set_out"]) == 5
    assert payload["reference_gradient"]["height_m"] == 0.5
    assert "--auto-limits" in payload["provenance"]["command"]
    assert payload["outputs"] == []


@pytest.mark.parametrize("level", ["brief", "standard", "full"])
def test_report_detail(tmp_path, level):
    main(
        [
            str(MAKINEN),
            "-o",
            str(tmp_path),
            "--report",
            level,
            "--gradient",
            "0.71",
            "--sets",
        ]
    )
    report = (tmp_path / "makinen2010_table1_vgg_fit.txt").read_text()
    assert "SHA-256:" in report
    assert "Local gradients" in report and "Measurement sets" in report
    assert ("Full fit:" in report) == (level == "full")
    assert ("Full covariance matrix" in report) == (level == "full")
    assert ("Data:\n" in report) == (level != "brief")
    assert ("Full-precision coefficients and covariance" in report) == (
        level != "brief"
    )
    if level == "brief":
        assert "Reference gradient:" in report and "a1: -441.191" in report


def test_config_precedence_and_portable_replay(tmp_path, monkeypatch, capsys):
    config = tmp_path / "settings.toml"
    config.write_text("""degree = 1
height_unit = "m"
gravity_unit = "uGal"
reference_height = 0.5
format = "pdf"
report = "brief"
show_legend = true
auto_limits = true
leave_one_set_out = true
compare = [1, 2]
sets = true
columns = [1, 4, 5, 6]
""")
    monkeypatch.chdir(MAKINEN.parent)
    main([MAKINEN.name, "--json", "-s", "--config", str(config)])
    payload = json.loads(capsys.readouterr().out)
    assert payload["degree"] == 1 and payload["set_summary"]
    assert len(payload["comparison"]) == 2
    assert payload["leave_one_set_out"]
    assert payload["reference_gradient"]["height_m"] == 0.5
    replay = payload["provenance"]["command"]
    assert "--config" not in replay and "--format=pdf" in replay
    assert "--show-legend" in replay and "--report=brief" in replay
    main(shlex.split(replay)[1:])
    assert json.loads(capsys.readouterr().out) == payload
    main(
        [
            MAKINEN.name,
            "-d",
            "2",
            "--ref",
            "0.71",
            "--no-sets",
            "--no-legend",
            "--no-loso",
            "--no-compare",
            "--fixed-limits",
            "--no-full-fit",
            "--format",
            "png",
            "--json",
            "-o",
            str(tmp_path),
            "--config",
            str(config),
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["degree"] == 2 and not payload["set_summary"]
    assert not payload["comparison"] and not payload["leave_one_set_out"]
    assert payload["reference_gradient"]["height_m"] == 0.71
    assert (tmp_path / "makinen2010_table1_vgg_fit.png").exists()
    report = (tmp_path / "makinen2010_table1_vgg_fit.txt").read_text()
    assert "Data:\n" in report and "Full fit:" not in report


@pytest.mark.parametrize(
    "content",
    [
        "degree = true",
        "degree = 0",
        "overwrite = true",
        'format = "jpg"',
        "unknown = 2",
        "xlim = [3,1]",
        'report = "bad"',
        "columns = [1,2]",
        "broken = [",
    ],
)
def test_invalid_config(tmp_path, capsys, content):
    config = tmp_path / "bad.toml"
    config.write_text(content)
    with pytest.raises(SystemExit) as error:
        main([str(MAKINEN), "-o", str(tmp_path), "--config", str(config)])
    assert error.value.code == 2
    assert "bad.toml" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [config]


def test_two_help_levels(capsys):
    pages = []
    for flag in ("--help", "--help-all"):
        with pytest.raises(SystemExit) as exc:
            main([flag])
        assert exc.value.code == 0
        pages.append(capsys.readouterr().out)
    compact, extended = pages
    assert len(compact) < len(extended)
    for flag in ("--help-all", "--show-config", "--check", "--transfer", "--loso"):
        assert flag in compact and flag in extended
    for flag in (
        "--no-full-fit",
        "--reference-height",
        "--gravity-unit",
        "--highlight-set",
        "--fixed-limits",
    ):
        assert flag in extended
    assert "--no-full-fit" not in compact


def test_show_config_origins_without_fit(tmp_path, capsys):
    source = tmp_path / "header.csv"
    source.write_text(MAKINEN.read_text().splitlines()[0] + "\n")
    config = tmp_path / "station.toml"
    config.write_text(
        "degree=1\nreference_height=0.5\nshow_legend=true\ncompare=[1,2]\n"
    )
    out = tmp_path / "unused"
    main(
        [
            str(source),
            "--show-config",
            "--json",
            "-o",
            str(out),
            "-d",
            "2",
            "--no-legend",
            "--no-compare",
            "--config",
            str(config),
        ]
    )
    settings = json.loads(capsys.readouterr().out)
    assert not out.exists()
    assert settings["degree"] == {"value": 2, "source": "command line"}
    assert settings["reference_height"] == {"value": 0.5, "source": "station.toml"}
    assert settings["height_unit"] == {"value": "m", "source": "CSV header"}
    assert settings["show_legend"] == {"value": False, "source": "command line"}
    assert settings["compare"] == {"value": None, "source": "command line"}
    assert settings["format"] == {"value": "png", "source": "default"}
    main([str(SOCHI_TIES), "--show-config", "--ref", "0.71"])
    table = capsys.readouterr().out
    assert re.search(r"height_unit\s+default\s+mm", table)
    assert re.search(r"reference_height\s+command line\s+0.71", table)


def test_inspection_counts_redundancy_by_campaign(tmp_path, capsys):
    source = tmp_path / "ties.csv"
    source.write_text(
        "campaign_id,set_id,h1,h2,delta_g\n"
        "A,1,0,500,-150\nA,1,500,0,150\nA,1,0,500,-150\n"
        "A,1,500,1000,-145\nA,1,0,1000,-295\n"
        "B,1,0,500,-151\nB,2,0,600,-176\n"
    )
    main([str(source), "--check", "--json", "-x", "B/2"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["inspection"] == dict(
        input_rows=7,
        retained_rows=6,
        distinct_heights=3,
        independent_differences=3,
        redundant_ties=3,
        duplicate_rows=[3],
        reversed_rows=[2],
    )
    assert payload["outputs"] == []


@pytest.mark.parametrize(
    ("rows", "messages"),
    [
        ("A,bad,100,1\nB,0,xx,\n", ["data row 1", "data row 2", "delta_g"]),
        (
            "A,0,100,1\nA,200,300,2\nB,0,100,1\nB,100,0,2\n",
            ["Set A has disconnected ties", "Set B has inconsistent ties"],
        ),
        ("A,0,100,1\n", ["Degree 2", "independent differences"]),
    ],
)
def test_check_collects_input_errors(tmp_path, capsys, rows, messages):
    source = tmp_path / "ties.csv"
    source.write_text("set_id,h1,h2,delta_g\n" + rows)
    with pytest.raises(SystemExit) as exc:
        main([str(source), "--check"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert all(message in err for message in messages)


def test_shared_results_and_merged_tables(tmp_path, capsys):
    args = [
        str(MAKINEN),
        "--sets",
        "--loso",
        "--transfer",
        "0.71",
        "0",
        "--compare",
        "--gradient",
        "0.71",
    ]
    main([*args, "-o", str(tmp_path)])
    captured = capsys.readouterr()
    assert len(captured.out.splitlines()) == 2
    assert captured.err.count("2004/4") == 1
    assert captured.err.count("-417.364") == 1
    assert captured.err.count("Max |shift|/u") == 1
    main([*args, "-s", "--json"])
    payload = json.loads(capsys.readouterr().out)
    report = (tmp_path / "makinen2010_table1_vgg_fit.txt").read_text()
    for text in (captured.err, report):
        assert f"{payload['transfers'][0]['gravity_difference']:+.2f}" in text
        assert f"{payload['comparison'][1]['aicc']:.2f}" in text
        assert f"{payload['set_summary'][0]['transfer_shift_ugal']:+.2f}" in text


@pytest.mark.parametrize(
    ("encoding", "color"), [("utf-8", True), ("utf-8", False), ("ascii", False)]
)
def test_terminal_width_and_fallback(monkeypatch, encoding, color):
    class Terminal(StringIO):
        def isatty(self):
            return True

        @property
        def encoding(self):
            return encoding

    stream = Terminal()
    monkeypatch.setattr("sys.stderr", stream)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "48")
    if color:
        monkeypatch.delenv("NO_COLOR", raising=False)
    else:
        monkeypatch.setenv("NO_COLOR", "1")
    main([str(MAKINEN), "-s", "--sets", "--loso", "--transfer", "0.71", "0"])
    text = stream.getvalue()
    assert ("\033[" in text) == color
    assert ("µGal" in text) == (encoding == "utf-8")
    assert "2004/4" in text and "Shift" in text
    assert max(map(len, re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines())) <= 48
    text.encode(encoding)


def test_quality_reuses_diagnostics_and_preserves_fit(capsys):
    base = [
        str(MAKINEN),
        "-s",
        "--json",
        "--ref",
        "2",
        "--gradient",
        "0.71",
        "--transfer",
        "0.71",
        "0",
    ]
    main(base)
    original = json.loads(capsys.readouterr().out)
    assert "quality" not in original
    main([*base, "--quality"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["coefficients"] == original["coefficients"]
    assert payload["covariance"] == original["covariance"]
    assert payload["excluded_sets"] == []
    statuses = {row["check"]: row["status"] for row in payload["quality"]}
    assert statuses == {
        "identifiability": "pass",
        "residual_df": "pass",
        "reference_height": "review",
        "predictions": "review",
        "leave_one_set_out": "not_run",
    }
    main([str(MAKINEN), "-s", "--quality", "--loso"])
    terminal = capsys.readouterr().err
    assert "Quality assessment" in terminal
    assert terminal.count("No transfer ratios exceed 1.") == 1


def test_quality_incomplete_and_minimum_df(tmp_path, capsys):
    source = tmp_path / "one.csv"
    source.write_text("set_id,h1,h2,delta_g\nA,0,500,-150\nA,0,1000,-296\n")
    main([str(source), "-s", "--quality", "--loso", "-d", "1", "--json"])
    checks = json.loads(capsys.readouterr().out)["quality"]
    assert any(
        row["status"] == "incomplete" and "A" in row["message"] for row in checks
    )
    assert any(
        row["check"] == "residual_df" and row["status"] == "review" for row in checks
    )
    assert not any("No transfer ratios" in row["message"] for row in checks)


@pytest.mark.parametrize("detail", ["brief", "standard", "full"])
def test_readable_report_preserves_detail_and_quality(tmp_path, capsys, detail):
    main(
        [
            str(MAKINEN),
            "-o",
            str(tmp_path),
            "--quality",
            "--loso",
            "--report",
            detail,
            "--report-layout",
            "readable",
            "--json",
            "--transfer",
            "0.71",
            "0",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    report = (tmp_path / "makinen2010_table1_vgg_fit.txt").read_text()
    assert "1. FIT SUMMARY" in report and "2. GRAVITY MODEL" in report
    assert "g(h) = a1 h + a2 h^2" in report
    assert "REQUESTED RESULTS" in report and "QUALITY ASSESSMENT" in report
    assert "SHA-256:" in report and "--report-layout=readable" in report
    for row in payload["quality"]:
        assert row["message"] in report
    assert ("FULL FIT" in report) == (detail == "full")
    assert ("INPUT OBSERVATIONS" in report) == (detail != "brief")
    if detail != "brief":
        assert f"a = {payload['coefficients']}" in report


@pytest.mark.parametrize("style", ["publication", "monochrome"])
def test_print_styles(tmp_path, monkeypatch, style):
    figures = []
    original = FloatingGravityFitResults.plot

    def capture(result, *args, **kwargs):
        fig = original(result, *args, **kwargs)
        figures.append(fig)
        return fig

    monkeypatch.setattr(FloatingGravityFitResults, "plot", capture)
    main(
        [
            str(MAKINEN),
            "-o",
            str(tmp_path),
            "--style",
            style,
            "--symmetric-x",
            "--legend",
            "--highlight",
            "2004/4",
        ]
    )
    fig = figures[0]
    ax = fig.axes[0]
    assert ax.get_xlim()[0] == -ax.get_xlim()[1]
    assert ax.get_ylim() == (0, 1.4)
    assert len(ax.patches) == 2
    assert any("Ref. 0.710 m" in t.get_text() for t in ax.texts)
    assert len(ax.get_legend().get_texts()) == 5
    assert len({line.get_marker() for line in ax.get_legend().get_lines()}) == 5
    assert any("uncertainty" in t.get_text() for t in fig.legends[0].get_texts())
    assert not plt.fignum_exists(fig.number)
    pixels = plt.imread(tmp_path / "makinen2010_table1_vgg_fit.png")
    if style == "monochrome":
        np.testing.assert_array_equal(pixels[:, :, 0], pixels[:, :, 1])
        np.testing.assert_array_equal(pixels[:, :, 1], pixels[:, :, 2])
    else:
        assert np.any(pixels[:, :, 0] != pixels[:, :, 2])


def test_print_config_and_overrides(tmp_path, capsys):
    config = tmp_path / "print.toml"
    config.write_text(
        'style="publication"\nreport_layout="readable"\nquality=true\nsymmetric_x=true\n'
    )
    args = [str(MAKINEN), "--config", str(config), "--show-config", "--json"]
    main(args)
    settings = json.loads(capsys.readouterr().out)
    assert settings["style"]["value"] == "publication"
    assert settings["report_layout"]["value"] == "readable"
    assert settings["xlim"]["value"] == "symmetric automatic"
    main(
        [
            *args,
            "--style",
            "standard",
            "--no-quality",
            "--xlim",
            "-1",
            "3",
            "--report-layout",
            "classic",
        ]
    )
    settings = json.loads(capsys.readouterr().out)
    assert not settings["quality"]["value"]
    assert settings["xlim"]["value"] == [-1, 3]
    assert settings["report_layout"]["value"] == "classic"
