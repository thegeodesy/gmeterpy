"""Vertical gravity results and Jaakko Mäkinen's reference fit."""

from ast import literal_eval
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import gmeterpy.units as u
from gmeterpy.cli.vgfit.report import write_report
from gmeterpy.models.vgg import (
    FloatingGravityFitResults,
    PolynomialVerticalGravity,
    PolynomialVerticalGravityFitResults,
)
from gmeterpy.models.vgg.floating import FloatingGravityFit

SOCHI_TIES = Path(__file__).resolve().parents[1] / "data/sochi.csv"


def _fit_ties(data, degree=2):
    return FloatingGravityFit(degree=degree).fit(
        data.level_1.to_numpy(dtype=float) / 1000 * u.m,
        data.level_2.to_numpy(dtype=float) / 1000 * u.m,
        data.delta_g.to_numpy(dtype=float) * u.uGal,
        set_id=data.runn,
    )


def _quadratic_data():
    # g(h) = -300 h + 12 h², with input heights in millimetres.
    data = pd.DataFrame(
        {
            "runn": [1, 1, 1, 2, 2, 2],
            "level_1": [0, 0, 0, 0, 0, 0],
            "level_2": [500, 1000, 1500, 500, 1000, 1500],
            "delta_g": [-147, -288, -423, -147, -288, -423],
        }
    )

    return data


@pytest.fixture
def quadratic_fit():
    return _fit_ties(_quadratic_data())


def test_fit_recovers_quadratic(quadratic_fit, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = _fit_ties(_quadratic_data(), degree=2)

    assert isinstance(result, FloatingGravityFitResults)
    assert type(result.regression.model).__name__ == "OLS"
    np.testing.assert_allclose(
        result.fitted_model.coefficients, [0, -300, 12], atol=1e-10
    )
    np.testing.assert_allclose(result.observations.resid, 0, atol=1e-10)
    assert list(result.parameter_covariance.columns[-2:]) == ["a1", "a2"]
    assert result.fitted_model.covariance.shape == (3, 3)

    assert list(tmp_path.iterdir()) == []


def test_correction_and_gradient(quadratic_fit):
    assert quadratic_fit.fitted_model.gravity_difference(
        np.asarray(0.5) * u.m, np.asarray(1.5) * u.m
    )[0].to_value(u.uGal) == pytest.approx(-276)
    assert quadratic_fit.fitted_model.gravity_difference(
        np.asarray(1.5) * u.m, np.asarray(0.5) * u.m
    )[0].to_value(u.uGal) == pytest.approx(276)
    assert (
        quadratic_fit.fitted_model.gravity_difference(
            np.asarray(0.5) * u.m, np.asarray(0.5) * u.m
        )[0].to_value(u.uGal)
        == 0
    )
    np.testing.assert_allclose(
        quadratic_fit.fitted_model.gravity_difference(
            np.asarray(0) * u.m, np.asarray([0.5, 1, 1.5]) * u.m
        )[0].to_value(u.uGal),
        [-147, -288, -423],
    )
    assert quadratic_fit.fitted_model.gradient(np.asarray(1) * u.m)[0].to_value(
        u.uGal / u.m
    ) == pytest.approx(-276)
    np.testing.assert_allclose(
        quadratic_fit.fitted_model.gradient(np.asarray([0.5, 1.5]) * u.m)[0].to_value(
            u.uGal / u.m
        ),
        [-288, -264],
    )


def test_fit_owns_one_fitted_model(quadratic_fit):
    model = quadratic_fit.fitted_model
    np.testing.assert_allclose(model.coefficients, [0, -300, 12], atol=1e-10)
    assert quadratic_fit.fitted_model is model
    np.testing.assert_array_equal(
        model.covariance,
        np.pad(quadratic_fit.parameter_covariance.iloc[-2:, -2:], ((1, 0), (1, 0))),
    )
    assert model.gravity_difference(np.asarray(0.5) * u.m, np.asarray(1.5) * u.m)[
        0
    ].to_value(u.uGal) == pytest.approx(
        quadratic_fit.fitted_model.gravity_difference(
            np.asarray(0.5) * u.m, np.asarray(1.5) * u.m
        )[0].to_value(u.uGal)
    )
    covariance = model.covariance
    covariance[:] = 999
    assert quadratic_fit.fitted_model.gravity_difference(
        np.asarray(0.5) * u.m, np.asarray(1.5) * u.m
    )[0].to_value(u.uGal) == pytest.approx(-276)


def test_fit_diagnostics(quadratic_fit):
    assert quadratic_fit.number_of_observations == 8
    assert quadratic_fit.number_of_unknowns == 4
    assert quadratic_fit.degrees_of_freedom == 4
    np.testing.assert_allclose(quadratic_fit.residuals, 0, atol=1e-10)
    np.testing.assert_allclose(quadratic_fit.params, [0, 0, -300, 12], atol=1e-10)
    np.testing.assert_allclose(quadratic_fit.sigma, 0, atol=1e-10)
    assert quadratic_fit.s0 == pytest.approx(0, abs=1e-10)


def test_influence_table_uses_geodetic_residuals():
    data = _quadratic_data()
    data.loc[0, "delta_g"] += 3
    result = _fit_ties(data)
    influence = result.regression.get_influence()

    table = result.influence_table()

    pd.testing.assert_frame_equal(
        table[result.observations.columns], result.observations
    )
    np.testing.assert_allclose(table.leverage, influence.hat_matrix_diag)
    np.testing.assert_allclose(
        table.studentized_residual, -influence.resid_studentized_internal
    )
    np.testing.assert_allclose(table.cooks_distance, influence.cooks_distance[0])


def test_influence_table_handles_unit_leverage(tmp_path):
    result = FloatingGravityFit().fit(
        [0, 0, 0, 0] * u.m,
        [0.5, 0.5, 0.5, 1.0] * u.m,
        [-147, -146, -148, -288] * u.uGal,
        set_id=[1, 2, 3, 1],
    )

    table = result.influence_table()
    target = table.loc[table.h == 1.0].iloc[0]

    assert target.leverage == pytest.approx(1)
    assert np.isnan(target.studentized_residual)
    assert np.isnan(target.cooks_distance)

    path = tmp_path / "report.txt"
    assert target.unit_leverage
    write_report(result, path)
    report = path.read_text(encoding="utf-8")
    assert "Leave-one-set-out test:" not in report
    assert "\nData:\n" not in report


def test_influence_flags_do_not_exclude_sets():
    data = pd.read_csv(SOCHI_TIES)
    fitter = FloatingGravityFit()
    ties = (
        data.level_1.to_numpy() * u.mm,
        data.level_2.to_numpy() * u.mm,
        data.delta_g.to_numpy() * u.uGal,
    )
    result = fitter.fit(*ties, set_id=data.runn)
    diagnostic = result.influence_table()
    assert set(diagnostic.loc[diagnostic.inspect, "set_id"]) == {1, 5}
    assert result.excluded_set_ids == ()
    assert result.fitted_height_range == pytest.approx((0.258, 1.293))
    with pytest.raises(TypeError, match="auto_exclude has been removed"):
        fitter.fit(*ties, set_id=data.runn, auto_exclude=True)


@pytest.mark.parametrize("rename_runs", [False, True])
def test_fit_is_invariant_to_input_order_and_run_names(rename_runs):
    data = pd.read_csv(SOCHI_TIES)
    expected = _fit_ties(data)
    shuffled = data.sample(frac=1, random_state=12)
    names = {
        run: f"set-{10 - run}" if rename_runs else run for run in data.runn.unique()
    }
    shuffled = shuffled.assign(runn=shuffled.runn.map(names))

    result = _fit_ties(shuffled)

    np.testing.assert_allclose(
        result.fitted_model.coefficients,
        expected.fitted_model.coefficients,
    )
    np.testing.assert_allclose(
        result.fitted_model.covariance, expected.fitted_model.covariance
    )
    assert result.fitted_model.gravity_difference(
        np.asarray(0.258) * u.m, np.asarray(1) * u.m
    )[0].to_value(u.uGal) == pytest.approx(
        expected.fitted_model.gravity_difference(
            np.asarray(0.258) * u.m, np.asarray(1) * u.m
        )[0].to_value(u.uGal)
    )
    assert result.fitted_model.gravity_difference(
        np.asarray(0.258) * u.m, np.asarray(1) * u.m
    )[1].to_value(u.uGal) == pytest.approx(
        expected.fitted_model.gravity_difference(
            np.asarray(0.258) * u.m, np.asarray(1) * u.m
        )[1].to_value(u.uGal)
    )
    assert result.params.index.is_unique
    for run_id, name in names.items():
        assert result.params[f"offset[run={name}]"] == pytest.approx(
            expected.params[f"offset[run={run_id}]"]
        )


def test_jaakko_makinen_2010_polynomial_fit_ties(tmp_path):
    source = (
        Path(__file__).resolve().parents[2] / "examples/vgfit/makinen2010_table1.csv"
    )
    ties = pd.read_csv(source)  # All nine differences, including both loops.
    result = FloatingGravityFit(degree=2).fit(
        ties.lower_height_m.to_numpy() * u.m,
        ties.upper_height_m.to_numpy() * u.m,
        ties.gravity_difference_ugal.to_numpy() * u.uGal,
        set_id=ties.set_id,
        campaign_id=ties.campaign_id,
    )

    # Section 5 / Fig. 2a: published coefficients and one-sigma errors.
    np.testing.assert_allclose(
        result.params.iloc[-2:], [-441.2, 16.8], atol=0.05, rtol=0
    )
    np.testing.assert_allclose(result.sigma.iloc[-2:], [6.2, 5.0], atol=0.05, rtol=0)
    assert result.fitted_model.gravity_difference(
        np.asarray(1.2) * u.m, np.asarray(0.05) * u.m
    )[0].to_value(u.uGal) == pytest.approx(483.2, abs=0.05)
    assert result.fitted_model.gravity_difference(
        np.asarray(1.2) * u.m, np.asarray(0.05) * u.m
    )[1].to_value(u.uGal) == pytest.approx(1.8, abs=0.05)
    report = tmp_path / "table1.txt"
    write_report(result, report)
    assert result.tie_identifiers.set_key.unique().tolist() == [
        "1994/1",
        "1994/2",
        "2000/3",
        "2004/4",
        "2004/5",
    ]
    assert "9 ties in 5 sets across 3 campaigns" in report.read_text()
    assert "7 independent differences" in report.read_text()
    assert result.number_of_observations == 12
    assert result.number_of_unknowns == 7
    assert result.degrees_of_freedom == 5


def test_fit_preserves_input_and_converts_heights(quadratic_fit):
    data = _quadratic_data().astype(
        {"level_1": "Int64", "level_2": "Int64", "delta_g": "Float64"}
    )
    original = data.copy()
    result = _fit_ties(data)
    pd.testing.assert_frame_equal(data, original)
    np.testing.assert_allclose(sorted(result.observations.h.unique()), [0, 0.5, 1, 1.5])
    assert result.fitted_model.gravity_difference(
        np.asarray(0) * u.m, np.asarray(1) * u.m
    )[0].to_value(u.uGal) == pytest.approx(-288)


@pytest.mark.parametrize(
    "attribute",
    [
        "observations",
        "params",
        "sigma",
        "residuals",
        "parameter_covariance",
        "reference_heights",
    ],
)
def test_results_return_independent_copies(quadratic_fit, attribute):
    original = getattr(quadratic_fit, attribute)
    edited = getattr(quadratic_fit, attribute)
    edited.iloc[:] = 999

    assert getattr(quadratic_fit, attribute).equals(original)
    assert quadratic_fit.fitted_model.gravity_difference(
        np.asarray(0) * u.m, np.asarray(1) * u.m
    )[0].to_value(u.uGal) == pytest.approx(-288)


def test_results_snapshot_observations(quadratic_fit):
    observations = quadratic_fit.observations
    result = FloatingGravityFitResults(
        observations, quadratic_fit.regression, quadratic_fit.fitted_model
    )
    observations.loc[:, "h"] = 999
    observations.loc[:, "resid"] = 999
    pd.testing.assert_frame_equal(result.observations, quadratic_fit.observations)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_results_prepare_model_outputs(quadratic_fit, degree):
    fitted = _fit_ties(_quadratic_data(), degree=degree)
    observations = fitted.observations.drop(columns="resid")
    original = observations.copy()

    result = FloatingGravityFitResults(
        observations, fitted.regression, fitted.fitted_model
    )

    assert result.fitted_model.degree == degree
    assert result.fitted_model.covariance.shape == (degree + 1, degree + 1)
    np.testing.assert_allclose(
        result.fitted_model.gravity(np.asarray(fitted.observations.h) * u.m)[
            0
        ].to_value(u.uGal),
        fitted.fitted_model.gravity(np.asarray(fitted.observations.h) * u.m)[
            0
        ].to_value(u.uGal),
    )
    np.testing.assert_allclose(result.observations.resid, -fitted.regression.resid)
    pd.testing.assert_frame_equal(observations, original)


def test_report_preserves_pandas_formatting(quadratic_fit, tmp_path):
    formatter = "{:.8e}".format
    with pd.option_context("display.float_format", formatter):
        write_report(quadratic_fit, tmp_path / "report.txt")
        assert pd.get_option("display.float_format") is formatter


def test_parameter_summary_matches_full_summary(quadratic_fit):
    table = quadratic_fit.parameter_summary()
    assert table["Unit"].to_dict() == {
        "offset[run=1]": "uGal",
        "offset[run=2]": "uGal",
        "a1": "uGal/m",
        "a2": "uGal/m^2",
    }
    pd.testing.assert_frame_equal(
        table.drop(columns="Unit"), quadratic_fit.summary().tables[1]
    )
    pd.testing.assert_frame_equal(
        quadratic_fit.parameter_summary(alpha=0.10).drop(columns="Unit"),
        quadratic_fit.summary(alpha=0.10).tables[1],
    )


def test_report_starts_with_fit_summary(quadratic_fit, tmp_path):
    path = tmp_path / "report.txt"
    started = datetime.now(UTC).replace(microsecond=0)
    write_report(quadratic_fit, path)

    report = path.read_text(encoding="utf-8")
    summary = report.split("Fit summary:\n", 1)[1].split("\n\n", 1)[0]
    timestamp = summary.splitlines()[1].removeprefix("Generated at").strip()
    generated = datetime.fromisoformat(timestamp)
    assert generated.utcoffset() == timedelta(0)
    assert started <= generated <= datetime.now(UTC)
    summary = " ".join(summary.split())
    assert "Method Floating gravity OLS" in summary
    assert "Data used 6 ties in 2 sets" in summary
    assert (
        f"Residual SD {quadratic_fit.s0:.2f} uGal (4 residual degrees of freedom)"
        in summary
    )
    assert "Fitted level observations" not in summary
    assert "Fitted parameters" not in summary
    assert "Attention" not in summary
    assert report.index("Fit summary:") < report.index("Transfer model:")


def test_max_transfer_uncertainty_to_supplied_destination():
    errors = [0, 1.57, -1]
    model = PolynomialVerticalGravity([0, -300, 12], np.outer(errors, errors))

    result = model.max_transfer_uncertainty(
        0 * u.mm, 1500 * u.mm, destination=100 * u.mm
    )
    assert result is not None
    uncertainty, start, end = result
    assert uncertainty.to_value(u.uGal) == pytest.approx(0.469225)
    assert start.to_value(u.m) == pytest.approx(0.785)
    assert end.to_value(u.m) == pytest.approx(0.1)


def test_model_diagnostics_find_quadratic_transfer_maximum(quadratic_fit, tmp_path):
    # The one-dimensional covariance mode 1.57*h - h^2 has its minimum
    # at the lower endpoint and its maximum at h = 0.785 m.
    errors = [0, 1.57, -1]
    model = PolynomialVerticalGravity(
        quadratic_fit.fitted_model.coefficients, np.outer(errors, errors)
    )
    results = FloatingGravityFitResults(
        quadratic_fit.observations, quadratic_fit.regression, model
    )
    path = tmp_path / "report.txt"
    write_report(results, path)

    report = " ".join(path.read_text().split())
    assert "Max transfer uncertainty 0.6162 uGal from 0.000 to 0.785 m" in report
    assert (
        "Max transfer uncertainty to 0.000 m 0.6162 uGal from 0.785 m Fitted gradient"
        in report
    )


@pytest.mark.parametrize("zero_variance", [False, True])
def test_report_writes_transfer_status(
    quadratic_fit, tmp_path, monkeypatch, zero_variance
):
    def fail_optimization(*args, **kwargs):
        assert not zero_variance, "A constant-only covariance needs no optimization"
        return SimpleNamespace(success=False)

    monkeypatch.setattr("gmeterpy.numerics.polynomial.shgo", fail_optimization)
    results = quadratic_fit
    expected = "Optimization failed"
    if zero_variance:
        model = PolynomialVerticalGravity(
            quadratic_fit.fitted_model.coefficients, np.diag([1, 0, 0])
        )
        results = FloatingGravityFitResults(
            quadratic_fit.observations, quadratic_fit.regression, model
        )
        expected = "0 uGal"

    path = tmp_path / "report.txt"
    write_report(results, path)
    report = " ".join(path.read_text().split())
    assert (
        f"Max transfer uncertainty {expected} Max transfer uncertainty to 0.000 m"
        in report
    )
    if zero_variance:
        assert (
            "Max transfer uncertainty to 0.000 m 0 uGal Fitted gradient range" in report
        )
    assert "Transfer model:" in report


def test_model_diagnostics_find_maximum_secant_departure(tmp_path):
    heights = np.array([0.25, 0.5, 0.75, 1])
    fit = FloatingGravityFit(degree=3).fit(
        np.zeros_like(heights) * u.m,
        heights * u.m,
        heights**3 * u.uGal,
        set_id=[1] * len(heights),
    )
    path = tmp_path / "report.txt"
    write_report(fit, path)

    report = " ".join(path.read_text().split())
    assert "Largest departure from secant -0.3849 uGal at 0.577 m" in report


def test_model_diagnostics_optimize_both_transfer_endpoints(tmp_path):
    lower = -1.5
    heights = np.array([-1, -0.5, 0.5, 1, 1.5])
    fit = FloatingGravityFit(degree=3).fit(
        np.full_like(heights, lower) * u.m,
        heights * u.m,
        (heights**3 - lower**3) * u.uGal,
        set_id=[1] * len(heights),
    )
    # This covariance mode has its global extrema at +/-peak on [-1.5, 1.5].
    peak = 0.963
    errors = [0, -3 * peak**2, 0, 1]
    model = PolynomialVerticalGravity([0, 0, 0, 1], np.outer(errors, errors))
    results = FloatingGravityFitResults(fit.observations, fit.regression, model)
    path = tmp_path / "report.txt"
    write_report(results, path)

    report = " ".join(path.read_text().split())
    assert (
        f"Max transfer uncertainty {4 * peak**3:.4g} uGal from -0.963 to 0.963 m"
    ) in report
    assert "Fitted gradient range 0 to 6.75 uGal/m" in report


def test_set_report_uses_unrounded_transfer_shift(quadratic_fit, tmp_path):
    transfers = pd.DataFrame(
        {
            "omitted_set_id": [1, 2],
            "h1": [0.5, 0.5],
            "h2": [1.0, 1.0],
            "full_fit_uncertainty": [1.0, 1.0],
            "full_fit_extrapolated": [False, False],
            "refit_extrapolated": [True, False],
            "transfer_shift": [1.0, -1.000001],
        }
    )
    held_out = pd.DataFrame(
        {"set_id": [1], "refit_height_min": [0.75], "refit_height_max": [1.5]}
    )
    path = tmp_path / "report.txt"
    write_report(
        quadratic_fit, path, held_out_ties=held_out, held_out_transfers=transfers
    )

    report = path.read_text()
    assert "1 +1.00 -- 2 -1.00 -- *" in " ".join(report.split())
    assert "Compared before rounding." in report
    assert (
        "If omitted: Set 1\n"
        "  Fitted height range    [0.000, 1.500] -> [0.750, 1.500] m\n"
        "  Transfer coverage      Extrapolated after omission\n"
    ) in report


def test_report_keeps_review_note_after_a_clean_refit(tmp_path):
    results = FloatingGravityFit(degree=1).fit(
        [0] * 5 * u.m,
        [1] * 5 * u.m,
        [-301, -299, -301, -299, -330] * u.uGal,
        set_id=[1, 2, 3, 4, 5],
        exclude_sets=[5],
    )
    path = tmp_path / "report.txt"

    write_report(
        results, path, review_note="Excluded set 5 after checking field records."
    )

    report = path.read_text()
    assert "Final-fit inspection" not in report
    assert "Fitted gradient range -300 uGal/m (constant)" in " ".join(report.split())
    assert "Largest departure from secant 0 uGal" in " ".join(report.split())
    summary = report.split("Fit summary:", 1)[1].split("\n\n", 1)[0]
    assert " ".join(summary.splitlines()[-1].split()) == "Excluded sets 1 (5)"
    assert (
        "\n\n"
        "Review note:\n************\nExcluded set 5 after checking field records."
        in report
    )
    assert "Review note" not in summary


def test_report_lists_full_fit_and_recreates_transfer_model(quadratic_fit, tmp_path):
    path = tmp_path / "report.txt"
    write_report(quadratic_fit, path, input_source="private-source.csv")

    report = path.read_text(encoding="utf-8")
    assert "private-source.csv" not in report
    transfer_section, full_fit = report.split("Transfer model:\n", 1)[1].split(
        "\n\nFull fit:\n", 1
    )
    assert (
        "Use heights in metres.\nGravity differences and uncertainties are in uGal."
        in transfer_section
    )
    assert transfer_section.isascii()
    assert (
        "  a = [a0, a1, a2]^T\n"
        "  h = [1, h^1, h^2]  (height vector)\n"
        "  g(h) = a0 + a1*h^1 + a2*h^2 = h @ a\n"
        "  d = [0, h2^1 - h1^1, h2^2 - h1^2]\n"
        "  delta_g = g(h2) - g(h1) = d @ a\n"
    ) in transfer_section
    assert "u(delta_g) = sqrt(d @ C @ d^T)" in transfer_section
    assert "a0 is fixed at 0." in transfer_section
    assert (
        "a and the rows and columns of C follow the order [a0, a1, a2]."
        in transfer_section
    )
    vector, matrix = transfer_section.rsplit("\na = ", 1)[1].split("\nC = ", 1)
    coefficients = literal_eval(vector)
    covariance = literal_eval(matrix)
    recreated = PolynomialVerticalGravity(coefficients, covariance, units=(u.uGal, u.m))
    np.testing.assert_array_equal(
        recreated.coefficients, quadratic_fit.fitted_model.coefficients
    )
    np.testing.assert_array_equal(
        recreated.covariance, quadratic_fit.fitted_model.covariance
    )

    table, covariance_section, _ = full_fit.split("\n\n", 2)
    _, note, header, *parameter_rows = table.splitlines()
    assert note == "Offset labels give the set ID and reference height where available."
    assert " ".join(header.split()) == "Parameter Estimate Std. err. Unit"
    rows = [line.strip().rsplit(maxsplit=3) for line in parameter_rows]
    assert len(rows) == 4
    assert rows[:2] == [
        ["a1", "-300.000", "0.000", "uGal/m"],
        ["a2", "12.000", "0.000", "uGal/m^2"],
    ]
    for run, row in enumerate(rows[2:], start=1):
        name = f"offset[run={run}]"
        assert row == [
            f"offset[{run}, 0.000 m]",
            f"{quadratic_fit.params[name]:z.3f}",
            f"{quadratic_fit.sigma[name]:.3f}",
            "uGal",
        ]
    labels = ["a1", "a2", "offset[1]", "offset[2]"]
    heading, units, header, *covariance_rows = covariance_section.splitlines()
    assert heading == "Full covariance matrix"
    assert units == "Entries use products of parameter units."
    assert header.split() == ["Parameter", *labels]
    assert [row.split()[0] for row in covariance_rows] == labels
    expected_order = ["a1", "a2", "offset[run=1]", "offset[run=2]"]
    np.testing.assert_array_equal(
        np.array([row.split()[1:] for row in covariance_rows], dtype=float),
        quadratic_fit.parameter_covariance.loc[
            expected_order, expected_order
        ].to_numpy(),
    )


def test_report_uses_lowest_level_when_ties_start_above_target(tmp_path):
    fit = FloatingGravityFit(degree=1).fit(
        [710, 710] * u.mm, [300, 900] * u.mm, [0, -57] * u.uGal, set_id=[1, 1]
    )
    path = tmp_path / "report.txt"
    write_report(fit, path)

    assert fit.fitted_height_range[0] == pytest.approx(0.300)
    assert fit.reference_heights[1] == pytest.approx(0.300)
    assert "offset[1, 0.300 m]" in path.read_text()


def test_plot_leaves_figure_with_caller(quadratic_fit, tmp_path):
    figure = quadratic_fit.plot()
    try:
        figure.savefig(tmp_path / "plot.png")
        assert plt.fignum_exists(figure.number)
        ax = figure.axes[0]
        assert ax.get_autoscalex_on()
        assert ax.get_autoscaley_on()
        curve = ax.lines[2]
        heights = curve.get_ydata()
        # The secant from 0 to 1 m for g(h) = -300 h + 12 h² is -288 µGal/m.
        np.testing.assert_allclose(
            curve.get_xdata(),
            -12 * heights + 12 * heights**2,
            atol=1e-10,
        )
        np.testing.assert_allclose(heights[[0, -1]], [0, 1.5])
        assert ax.get_xlabel().startswith("Detrended gravity")
    finally:
        plt.close(figure)


def test_plot_presentation_options(quadratic_fit):
    observations = quadratic_fit.observations.copy()
    coefficients = quadratic_fit.fitted_model.coefficients.copy()
    figure = quadratic_fit.plot(
        h_ref=0.8,
        subtract_gradient=-300,
        xlim=(-10, 50),
        ylim=(-0.1, 2),
        height_range=(0, 1.8),
    )
    try:
        ax = figure.axes[0]
        assert ax.get_xlim() == (-10, 50)
        assert ax.get_ylim() == (-0.1, 2)
        curve = ax.lines[2]
        heights = curve.get_ydata()
        np.testing.assert_allclose(heights[[0, -1]], [0, 1.5])
        np.testing.assert_allclose(curve.get_xdata(), 12 * heights**2, atol=1e-10)
        extrapolated = next(
            line for line in ax.lines if line.get_label() == "Extrapolated fit"
        )
        assert extrapolated.get_linestyle() == "--"
        extrapolated_heights = extrapolated.get_ydata()[
            np.isfinite(extrapolated.get_xdata())
        ]
        np.testing.assert_allclose(extrapolated_heights[[0, -1]], [1.5, 1.8])
        for line, (_, group) in zip(
            ax.lines[:2], observations.groupby("set_id"), strict=True
        ):
            group = group.sort_values("h", kind="stable")
            np.testing.assert_allclose(
                line.get_xdata(), 12 * group.h**2 - group.resid, atol=1e-10
            )
        band = ax.collections[0]
        assert band.get_label() == "Standard uncertainty relative to 0.800 m"
        vertices = band.get_paths()[0].vertices
        reference = vertices[vertices[:, 1] == 0.8, 0]
        assert reference.size > 0
        np.testing.assert_allclose(reference, 12 * 0.8**2)
        np.testing.assert_allclose(ax.lines[-1].get_ydata(), [0.8, 0.8])
        assert ax.get_xlabel().startswith("Detrended gravity")
        assert "subtracted" in ax.get_title()
        assert "Ref. height 0.800 m" in ax.get_title()
        assert "\n" not in ax.get_title()
        assert not figure.legends
    finally:
        plt.close(figure)
    pd.testing.assert_frame_equal(quadratic_fit.observations, observations)
    np.testing.assert_array_equal(quadratic_fit.fitted_model.coefficients, coefficients)


def test_plot_without_covariance_leaves_no_figure(quadratic_fit):
    result = FloatingGravityFitResults(
        quadratic_fit.observations,
        quadratic_fit.regression,
        PolynomialVerticalGravity(quadratic_fit.fitted_model.coefficients),
    )
    figures = plt.get_fignums()

    with pytest.raises(ValueError, match="Coefficient covariance is required"):
        result.plot()

    assert plt.get_fignums() == figures


def test_plot_connects_observations_in_height_order():
    result = FloatingGravityFit().fit(
        [0, 0, 0] * u.m,
        [0.500, 0.501, 1.0] * u.m,
        [-149, -148, -290] * u.uGal,
        set_id=[1, 1, 1],
    )

    figure = result.plot()
    try:
        np.testing.assert_array_equal(
            figure.axes[0].lines[0].get_ydata(), [0, 0.500, 0.501, 1.0]
        )
    finally:
        plt.close(figure)


def test_plot_reconstructs_noisy_observations():
    result = _fit_ties(pd.read_csv(SOCHI_TIES))
    figure = result.plot(subtract_gradient=-300)
    try:
        ax = figure.axes[0]
        groups = list(result.observations.groupby("set_id"))
        for line, (run_id, group) in zip(ax.lines[: len(groups)], groups, strict=True):
            group = group.sort_values("h", kind="stable")
            offset = result.params[f"offset[run={run_id}]"]
            np.testing.assert_allclose(
                line.get_xdata(), group.g - offset + 300 * group.h, atol=1e-10
            )
            predicted = offset + result.fitted_model.gravity(np.asarray(group.h) * u.m)[
                0
            ].to_value(u.uGal)
            np.testing.assert_allclose(group.resid, predicted - group.g, atol=1e-10)
        height = result.observations.h.min()
        fitted, _ = result.fitted_model.gravity(height * u.m)
        _, uncertainty = result.fitted_model.gravity_difference(
            0.710 * u.m, height * u.m
        )
        vertices = ax.collections[0].get_paths()[0].vertices
        limits = np.unique(vertices[vertices[:, 1] == height, 0])
        np.testing.assert_allclose(
            limits,
            (fitted + np.array([-1, 1]) * uncertainty).to_value(u.uGal) + 300 * height,
        )
    finally:
        plt.close(figure)


def test_fit_requires_positive_degree():
    with pytest.raises(ValueError, match="degree must be at least one"):
        _fit_ties(_quadratic_data(), degree=0)


def test_prediction_table_from_shared_results(quadratic_fit):
    results = PolynomialVerticalGravityFitResults(
        quadratic_fit.regression, quadratic_fit.fitted_model
    )
    h1, h2 = 100 * u.cm, [50, 150] * u.cm

    table = results.prediction_table(h1, h2)

    np.testing.assert_allclose(table.h1, [1, 1])
    np.testing.assert_allclose(table.h2, [0.5, 1.5])
    np.testing.assert_allclose(table.gravity_difference, [141, -135])
    np.testing.assert_allclose(table.mean_gradient, [-282, -270])


def test_prediction_table_flags_heights_outside_the_fit():
    results = FloatingGravityFit(degree=1).fit(
        [0, 0, 0] * u.m,
        [0.5, 1, 2] * u.m,
        [-150, -300, np.nan] * u.uGal,
        set_id=[1, 1, 1],
        missing="drop",
    )

    table = results.prediction_table([1, 2, 1, 1] * u.m, [0, 0, 2, -0.1] * u.m)

    assert results.fitted_height_range == (0, 1)
    assert results.tie_identifiers.source_row.tolist() == [1, 2]
    assert table.extrapolated.tolist() == [False, True, True, True]
