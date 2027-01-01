"""Independent session fits on corrected drops before automatic screening."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from thegeodesy import u

from gmeterpy.meters.gabl import GABLProject, process_project


def sessions():
    # The last reading of each session lies outside the wave's support.
    offsets = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 200]
    return pd.DataFrame(
        dict(
            seance=np.repeat(["A", "B"], 12),
            azimuth="n",
            series=np.tile(np.repeat([1, 2], 6), 2),
            nn=np.tile(np.arange(1, 7), 4),
            g=981_000_000.0 + np.tile(offsets, 2),
            c_bias=np.repeat([30.0, -70.0], 12),
            accepted=True,
        ),
        index=pd.date_range("2025-01-01", periods=12, freq="10s").repeat(2),
    )


def test_session_weights_and_sampling_error():
    rows = sessions()
    result = GABLProject(data=rows).andrews_sessions()
    summary = result.summary
    assert summary.index.tolist() == ["A", "B"]
    assert summary.drops.tolist() == [11, 11]
    assert summary.used.tolist() == [12, 12]
    assert result.drops.time.tolist() == rows.index.tolist()
    assert result.drops.used.all()

    # Check the session-only model against a separate intercept-only
    # regression on centred readings, including the zero-weight tail.
    offsets = rows.g.to_numpy()[:12] - 981_000_000.0
    reference = sm.RLM(offsets, np.ones((12, 1)), M=sm.robust.norms.AndrewWave()).fit(
        conv="coefs", tol=1e-12, maxiter=100, cov="H1"
    )
    np.testing.assert_allclose(
        summary.g_result, [981000030.0, 980999930.0], rtol=0, atol=1.2e-7
    )
    # The scale and H1 error concern centred values, not absolute gravity.
    np.testing.assert_allclose(summary.stderr, reference.bse[0], atol=1e-10, rtol=0)
    np.testing.assert_allclose(summary.scale, reference.scale, atol=1e-10, rtol=0)
    expected = np.tile(reference.weights, 2)
    np.testing.assert_allclose(result.drops.weight, expected, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        result.drops.normalised_weight,
        expected / reference.weights.sum(),
        atol=1e-10,
        rtol=0,
    )


def test_review_choices_and_automatic_rejections(fitted_project):
    reviewed = fitted_project.revise_screening(
        reject=("first", 1, 2), reinstate=("first", 1, 12), reason="Field notes"
    )
    before = reviewed.drop_review
    final = reviewed.occupation.final.copy()
    result = reviewed.andrews_sessions()

    drops = result.drops.set_index(["seance", "series", "nn"])
    assert not drops.loc[("first", 1, 1), "used"]  # prior exclusion
    assert not drops.loc[("first", 1, 2), "used"]  # operator decision
    assert drops.loc[("first", 1, 12), "used"]  # reinstated
    assert drops.loc[("second", 1, 12), "used"]  # previously sigma-clipped
    assert (drops.loc[~drops.used, "weight"] == 0).all()
    assert result.summary.used.tolist() == [10, 12]

    result.drops["g_result"] = 0.0
    pd.testing.assert_frame_equal(reviewed.drop_review, before, check_exact=True)
    pd.testing.assert_frame_equal(reviewed.occupation.final, final, check_exact=True)


def test_nonfinite_and_unestimable_sessions():
    rows = sessions()
    rows.iloc[0, rows.columns.get_loc("g")] = np.nan
    result = GABLProject(data=rows).andrews_sessions()
    assert not result.drops.used.iloc[0]
    assert result.drops.weight.iloc[0] == 0
    rows.loc[rows.seance == "B", "accepted"] = False
    with pytest.raises(ValueError, match="session 'B'"):
        GABLProject(data=rows).andrews_sessions()


@pytest.mark.parametrize(
    "options",
    [{"sigma": 2}, {"mean_by": "seance"}, {"reject_by": "azimuth"}],
)
def test_reject_occupation_options(tmp_path, options):
    with pytest.raises(ValueError, match="Andrews sessions"):
        process_project(tmp_path, andrews_sessions=True, **options)


def test_corrected_gravity_in_mgal():
    data = sessions().drop(columns="c_bias")
    data.index = data.index.tz_localize("Asia/Kolkata")
    data["g"] /= 1000
    project = GABLProject(data=data, units={"g": u.mGal})
    result = project.andrews_sessions()

    assert result.ocean_loading["unit"] == str(u.uGal)
    assert result.drops.time.tolist() == data.index.tz_convert("UTC").tolist()
    assert str(result.drops.time.dt.tz) == "UTC"
    np.testing.assert_allclose(result.summary.g_result, 981000000, atol=1.2e-7, rtol=0)
    np.testing.assert_allclose(
        result.drops.g_result, data.g * 1000, atol=1.2e-7, rtol=0
    )


def test_singular_fit_has_session_label():
    data = sessions()
    data.loc[data.seance == "B", "g"] = 981000000.0
    with pytest.raises(ValueError, match="session 'B'"):
        GABLProject(data=data).andrews_sessions()


def test_stale_occupation_requires_recalculation(fitted_project):
    fitted_project.data["g_result"] += 1
    with pytest.raises(ValueError, match="Recalculate"):
        fitted_project.andrews_sessions()


@pytest.mark.parametrize(
    "values",
    [
        [True, True, False],
        [1 + 2j, 2 + 3j, 3],
        [2**60 - 1, 2**60, 2**60 + 1],
        [1.0, 2.0, 1e307],
    ],
)
def test_invalid_gravity_cannot_be_silently_dropped(values):
    data = sessions().drop(columns="c_bias").iloc[:3].copy()
    data["g"] = values
    with pytest.raises(ValueError, match="gravity"):
        GABLProject(data=data, units={"g": u.mGal}).andrews_sessions()
