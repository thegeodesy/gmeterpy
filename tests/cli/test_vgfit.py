"""Regression checks for the vertical gradient fitting workflow."""

import re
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
        ("--auto-limits",),
        ("--xlim", "-20", "50"),
        ("--ylim", "0", "2"),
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


def test_command_closes_figure_when_saving_fails(tmp_path):
    figures = plt.get_fignums()
    with pytest.raises(FileNotFoundError):
        main([str(SOCHI_TIES), "-o", str(tmp_path / "missing")])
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
