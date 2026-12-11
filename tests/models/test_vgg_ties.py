"""Preparation of vertical gravity ties."""

import pandas as pd
import pytest

import gmeterpy.units as u
from gmeterpy.cli.vgfit.report import write_report
from gmeterpy.models.vgg.floating import FloatingGravityFit, _peak_transfer_ratio
from gmeterpy.models.vgg.polynomial import PolynomialVerticalGravity


@pytest.mark.parametrize(
    ("height_range", "expected"),
    [
        ((0.25, 1.25), (0.75, 0.75, 2)),
        ((0, 0.25), (0.25, 0.25, 2**0.5)),
        ((-0.5, 0), (0, 0, 1 / 0.8125**0.5)),
    ],
)
def test_peak_transfer_ratio_finds_interior_and_boundary_maxima(height_range, expected):
    # After cancelling the transfer height, the ratio is
    # 1 / sqrt((h - 0.75)**2 + 0.25).
    primary = PolynomialVerticalGravity(
        [0, -300, 12],
        [[0, 0, 0], [0, 0.8125, -0.75], [0, -0.75, 1]],
    )
    refit = PolynomialVerticalGravity([0, -301, 12])

    assert _peak_transfer_ratio(primary, refit, height_range) == pytest.approx(expected)


def test_prepare_observations():
    data = pd.DataFrame(
        {
            "runn": [2, 1, 1],
            "level_1": [200, 100, 100],
            "level_2": [700, 600, 1100],
            "delta_g": [-145, -146, -290],
            "std": [99, 1, 2],
        }
    )
    original = data.copy()
    expected = pd.DataFrame(
        {
            "g": [0.0, -146, -290, 0, -145],
            "h": [0.1, 0.6, 1.1, 0.2, 0.7],
            "set_id": [1, 1, 1, 2, 2],
        }
    )

    result = FloatingGravityFit().fit(
        data.level_1.to_numpy() * u.mm,
        data.level_2.to_numpy() * u.mm,
        data.delta_g.to_numpy() * u.uGal,
        set_id=data.runn,
    )
    observations = result.observations.drop(columns="resid")[["g", "h", "set_id"]]

    pd.testing.assert_frame_equal(observations, expected)
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("cycle", [False, True])
def test_mixed_directions_preserve_level_fit_and_covariance(cycle):
    fitter = FloatingGravityFit(degree=1)
    expected = fitter.fit(
        [0, 0] * u.m, [0.5, 1] * u.m, [-147, -288] * u.uGal, set_id=[1, 1]
    )
    ties = [(1, 0.5, 141), (0, 0.5, -147)]
    if cycle:
        ties.append((1, 0, 288))
    h1, h2, dg = zip(*ties, strict=True)
    result = fitter.fit(
        list(h1) * u.m, list(h2) * u.m, list(dg) * u.uGal, set_id=[1] * len(ties)
    )
    pd.testing.assert_frame_equal(result.observations, expected.observations)
    pd.testing.assert_frame_equal(
        result.parameter_covariance, expected.parameter_covariance
    )
    assert result.degrees_of_freedom == 1


@pytest.mark.parametrize(
    ("targets", "error"),
    [
        ([0.5, 1, 1], "inconsistent ties"),
        ([0.25, 1, 0.25], "disconnected ties"),
    ],
)
def test_invalid_tie_network(targets, error):
    with pytest.raises(ValueError, match=f"Set 1 has {error}"):
        FloatingGravityFit(degree=1).fit(
            [0, 0.5, 0] * u.m,
            targets * u.m,
            [-147, -141, -147] * u.uGal,
            set_id=[1, 1, 1],
        )


@pytest.mark.parametrize("start,end,dg", [(1, 0.5, 145), (0.5, 1, -145)])
def test_redundant_ties_preserve_level_weights(start, end, dg):
    fitter = FloatingGravityFit(degree=1)
    expected = fitter.fit(
        [0, 0] * u.m, [0.5, 1] * u.m, [-150, -295] * u.uGal, set_id=[1, 1]
    )
    result = fitter.fit(
        [1, 1, start] * u.m,
        [0, 0.5, end] * u.m,
        [295, 145, dg] * u.uGal,
        runn=[1, 1, 1],
    )
    pd.testing.assert_frame_equal(result.observations, expected.observations)
    pd.testing.assert_frame_equal(
        result.parameter_covariance, expected.parameter_covariance
    )
    assert result.reference_heights.loc[1] == 0
    assert result.number_of_ties == 3
    assert result.degrees_of_freedom == 1


def test_conflicting_common_reference_ties_fail_closure():
    with pytest.raises(ValueError, match=r"Set 1.*closure error"):
        FloatingGravityFit(degree=1).fit(
            [0, 0, 0] * u.m,
            [0.5, 0.5, 1] * u.m,
            [-150, -151, -295] * u.uGal,
            runn=[1, 1, 1],
        )


def test_fit_requires_identifiable_coefficients():
    with pytest.raises(ValueError, match="cannot identify a degree-2 polynomial"):
        FloatingGravityFit().fit(
            [0, 0, 0] * u.m,
            [0.5, 0.5, 0.5] * u.m,
            [-149, -150, -151] * u.uGal,
            set_id=[1, 2, 3],
        )


def test_fit_requires_residual_degrees_of_freedom():
    with pytest.raises(ValueError, match="needs residual degrees of freedom"):
        FloatingGravityFit().fit(
            [0, 0] * u.m,
            [0.5, 1] * u.m,
            [-147, -288] * u.uGal,
            set_id=[1, 1],
        )


@pytest.mark.parametrize("tolerance", [None, 6])
def test_leave_one_set_out_compares_transfers_and_predicts_original_ties(tolerance):
    transfers, held_out = FloatingGravityFit(degree=1).leave_one_set_out(
        [0, 0, 0, 0] * u.mm,
        [500, 500, 1000, 1000] * u.mm,
        [-150, -160, -300, -320] * u.uGal,
        set_id=["A", "B", "A", "B"],
        transfer_h1=0.5 * u.m,
        transfer_h2=[1, 1.5] * u.m,
        transfer_tolerance=tolerance,
    )

    assert transfers.omitted_set_id.tolist() == ["A", "A", "B", "B"]
    assert transfers.full_fit_delta_g.tolist() == pytest.approx([-155, -310] * 2)
    assert transfers.refit_delta_g.tolist() == pytest.approx([-160, -320, -150, -300])
    assert transfers.transfer_shift.tolist() == pytest.approx([-5, -10, 5, 10])
    assert transfers.transfer_tolerance_automatic.tolist() == [tolerance is None] * 4
    if tolerance is None:
        pd.testing.assert_series_equal(
            transfers.transfer_tolerance,
            transfers.full_fit_uncertainty,
            check_names=False,
        )
        assert transfers.transfer_tolerance_exceeded.tolist() == [True] * 4
    else:
        assert transfers.transfer_tolerance.tolist() == [tolerance] * 4
        assert transfers.transfer_tolerance_exceeded.tolist() == [
            False,
            True,
            False,
            True,
        ]
    assert transfers.full_fit_extrapolated.tolist() == [False, True, False, True]
    assert transfers.refit_extrapolated.tolist() == [False, True, False, True]
    assert transfers.fit_error.isna().all()
    assert held_out.set_id.tolist() == ["A", "B", "A", "B"]
    assert held_out.prediction_error.tolist() == pytest.approx([-10, 10, -20, 20])


def test_fit_and_refits_exclude_the_same_sets():
    fitter = FloatingGravityFit(degree=1)
    ties = (
        [0, 0, 0, 0, 0, 0] * u.m,
        [0.5, 1, 0.5, 1, 1, 2] * u.m,
        [-150, -300, -160, -320, -420, -840] * u.uGal,
    )
    set_id = ["A", "A", "B", "B", "C", "C"]

    result = fitter.fit(*ties, set_id=set_id, exclude_sets="C")
    _, held_out = fitter.leave_one_set_out(*ties, set_id=set_id, exclude_sets=["C"])

    assert result.excluded_set_ids == ("C",)
    assert result.observations.set_id.unique().tolist() == ["A", "B"]
    assert result.fitted_height_range == (0, 1)
    assert result.params["a1"] == pytest.approx(-310)
    assert held_out.set_id.tolist() == ["A", "A", "B", "B"]
    assert held_out.source_row.tolist() == [1, 2, 3, 4]
    assert held_out.prediction_error.tolist() == pytest.approx([-10, -20, 10, 20])


def test_pairless_leave_one_set_out_reports_transfer_test_unavailable(tmp_path):
    fitter = FloatingGravityFit(degree=1)
    ties = (
        [0, 0, 2, 2] * u.m,
        [0.5, 1, 2.5, 3] * u.m,
        [-150, -300, -160, -320] * u.uGal,
    )
    set_id = [1, 1, 2, 2]

    transfers, held_out = fitter.leave_one_set_out(*ties, set_id=set_id)

    assert transfers.empty
    assert held_out.prediction_error.tolist() == pytest.approx([-10, -20, 10, 20])
    path = tmp_path / "report.txt"
    result = fitter.fit(*ties, set_id=set_id)
    write_report(result, path, held_out_ties=held_out)
    report = path.read_text(encoding="utf-8")
    assert "Transfer test unavailable. Supply two distinct transfer heights." in report
    assert "Largest omission shift" not in report


def test_leave_one_set_out_flags_refit_without_residual_degrees_of_freedom():
    transfers, held_out = FloatingGravityFit().leave_one_set_out(
        [0, 0, 0, 0, 0] * u.m,
        [0.5, 1, 1.5, 0.5, 1] * u.m,
        [-147, -288, -423, -148, -289] * u.uGal,
        set_id=[1, 1, 1, 2, 2],
        transfer_h1=0.5 * u.m,
        transfer_h2=1 * u.m,
        uncertainty_destination=0 * u.m,
    )

    assert "residual degrees of freedom" in transfers.loc[0, "fit_error"]
    assert pd.isna(transfers.loc[0, "transfer_shift"])
    assert pd.isna(transfers.loc[0, "refit_uncertainty"])
    assert pd.isna(transfers.loc[0, "refit_extrapolated"])
    assert pd.isna(transfers.loc[1, "fit_error"])
    assert pd.notna(transfers.loc[1, "refit_uncertainty"])
    assert held_out.loc[held_out.set_id == 1, "refit_height_min"].isna().all()
    assert (
        held_out.loc[held_out.set_id == 1, "refit_max_transfer_uncertainty"]
        .isna()
        .all()
    )
    assert (
        held_out.loc[held_out.set_id == 2, "refit_max_transfer_uncertainty"]
        .notna()
        .all()
    )
    assert held_out.loc[held_out.set_id == 2, "refit_height_max"].tolist() == [1.5, 1.5]
    assert held_out.loc[held_out.set_id == 1, "prediction_error"].isna().all()
    assert pd.isna(transfers.loc[0, "transfer_tolerance_exceeded"])
    assert held_out.loc[held_out.set_id == 2, "prediction_error"].tolist() == (
        pytest.approx([1, 1])
    )


def test_campaign_scoped_sets_and_legacy_alias():
    fitter = FloatingGravityFit(degree=1)
    ties = ([0, 0, 0, 0] * u.m, [1, 2, 1, 2] * u.m, [-301, -600, -299, -601] * u.uGal)
    ids = dict(campaign_id=["A", "A", "B", "B"], runn=[1] * 4)
    fit = fitter.fit(*ties, **ids)
    equivalent = fitter.fit(*ties, set_id=["A/1", "A/1", "B/1", "B/1"])
    pd.testing.assert_series_equal(fit.params, equivalent.params)
    assert fit.tie_identifiers.set_id.tolist() == [1] * 4
    assert fit.tie_identifiers.set_key.tolist() == ["A/1", "A/1", "B/1", "B/1"]
    _, held = fitter.leave_one_set_out(*ties, **ids)
    assert held.source_row.tolist() == [1, 2, 3, 4]
    assert held.campaign_id.tolist() == ["A", "A", "B", "B"]
    assert held.predicted_delta_g.notna().all()
    reviewed = fitter.fit(*ties, **ids, exclude_sets=["A/1"])
    assert reviewed.tie_identifiers.source_row.tolist() == [3, 4]
    assert reviewed.excluded_set_ids == ("A/1",)


def test_independent_ties_and_identifier_validation():
    fitter = FloatingGravityFit(degree=2)
    ties = ([0, 0, 1] * u.m, [1, 2, 2] * u.m, [-300, -590, -289] * u.uGal)
    result = fitter.fit(
        *ties,
        campaign_id=["A"] * 3,
        set_id=[1, 2, 3],
        runn=[1] * 3,
    )
    assert result.degrees_of_freedom == 1
    assert result.number_of_observations == 6
    with pytest.raises(TypeError, match="CSV metadata"):
        fitter.fit(*ties, runn=[1] * 3, tie_id=[1, 1, 2])
    with pytest.raises(ValueError, match="Missing campaign_id"):
        fitter.fit(*ties, set_id=[1, 2, 3], campaign_id=["A", None, "A"])
