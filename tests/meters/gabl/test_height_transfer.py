"""GABL gravity at a specified height, with the original drop review intact."""

import json

import numpy as np
import pandas as pd
import pytest
from astropy import units as u

from gmeterpy.meters.gabl import GABLProject
from gmeterpy.models import VerticalGravityProfile


def profile(coefficients=(0, -100), *, height_range=(0.5, 1)):
    return VerticalGravityProfile(
        coefficients,
        station="A",
        height_datum="mark",
        height_range=height_range,
    )


def occupation():
    # Two sessions, four series. The last series is entirely rejected
    # and lies outside the range of the independent vertical survey.
    data = pd.DataFrame(
        dict(
            station="A",
            seance=["first"] * 4 + ["second"] * 4,
            azimuth="n",
            series=[1, 1, 2, 2] * 2,
            nn=[1, 2] * 4,
            g=[10.0, 12.0, 10.0, 12.0, 18.0, 22.0, 100.0, 102.0],
            h_eff=[0.5, 0.5, 0.7, 0.7, 0.7, 0.7, 1.2, 1.2],
            accepted=[True] * 6 + [False, False],
            doy=1,
            year=2025,
            xp=0.0,
            yp=0.0,
            pres=750.0,
            temp=20.0,
            err=1.0,
            v0=0.45,
        ),
        index=pd.DatetimeIndex(["2025-01-01"] * 8),
    )
    return GABLProject(data=data, meta={"height_datum": "mark"}).reprocess(
        mean_by="seance"
    )


def test_transfer_recomputes_weights_and_keeps_source_data():
    project = occupation()
    before = project.drop_contributions
    solution = project.transfer(height=100 * u.cm, profile=profile())
    rows = solution.drop_contributions

    pd.testing.assert_frame_equal(project.drop_contributions, before, check_exact=True)
    pd.testing.assert_frame_equal(solution.data, project.data, check_exact=True)
    assert project.reference_height is None
    assert solution.reference_height == 1 * u.m
    assert solution.occupation.final.height_datum.item() == "mark"
    assert solution.height_profile == profile()
    pd.testing.assert_series_equal(rows.id, before.id)
    pd.testing.assert_series_equal(rows.accepted, before.accepted)
    np.testing.assert_array_equal(rows.g_before_transfer, before.g_result)
    np.testing.assert_array_equal(rows.h_eff, project.data.h_eff)
    assert rows.extrapolated.tolist() == [False] * 6 + [True, True]
    assert (rows.reference_height_m == 1).all()
    assert (rows.weight[~rows.accepted] == 0).all()

    # Session means -29, -10 with squared SEMs 101/3 and 4.
    # Allow a few rounding units for the polynomial and averaging steps.
    np.testing.assert_allclose(
        rows.c_height, [-50] * 2 + [-30] * 4 + [np.nan] * 2, rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(
        solution.group_means.g_result, [-29, -10], rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(
        solution.group_means.err**2, [101 / 3, 4], rtol=0, atol=2e-14
    )
    assert before.weight.iloc[0] == pytest.approx(3 / 13, abs=1e-16)
    assert rows.weight.iloc[0] == pytest.approx(3 / 113, abs=1e-16)
    expected = (-29 * 12 - 10 * 101) / 113
    np.testing.assert_allclose(
        [
            solution.gravity.value,
            rows.contribution.sum(),
            solution.correction_summary.sum(),
        ],
        expected,
        rtol=0,
        atol=2e-14,
    )


def test_missing_height_only_blocks_accepted_drops():
    project = occupation()
    project.data.loc[~project.data.accepted, "h_eff"] = np.nan
    project.reprocess()
    rows = project.transfer(height=1 * u.m, profile=profile()).drop_contributions
    rejected = rows.loc[~rows.accepted]
    assert rejected.c_height.isna().all()
    assert rejected.extrapolated.all()
    assert (rejected.contribution == 0).all()

    project.data["h_eff"] = np.nan
    project.reprocess()
    with pytest.raises(ValueError, match="finite effective height"):
        project.transfer(height=1 * u.m, profile=profile(), allow_extrapolation=True)


def test_retarget_and_reprocess_always_start_at_original_heights():
    project = occupation()
    project.add_quantity_column("h_eff", project.data.h_eff.to_numpy() * 100 * u.cm)
    project.set_correction(
        "c_atm", lambda pressure: (pressure.value - 750) * 0.3, pressure="pres"
    )
    project.reprocess()
    vertical = profile((1e12, -340, 12), height_range=(0, 1.3))
    solution = project.transfer(height=1.3 * u.m, profile=vertical)
    assert solution.drop_contributions.c_height.iloc[0] == pytest.approx(
        -254.72, abs=1e-13
    )

    lower = solution.transfer(height=0.5 * u.m)
    direct = project.transfer(height=0.5 * u.m, profile=vertical)
    pd.testing.assert_frame_equal(
        lower.drop_contributions, direct.drop_contributions, check_exact=True
    )
    assert lower.drop_contributions.c_height.iloc[0] == 0

    for item in (project, solution):
        item.add_quantity_column("pres", np.array([752] * 7 + [760]) * u.cds.mmHg)
        assert item.gravity is None
        item.reprocess(reject_by="azimuth", sigma=1.5)
    fresh = project.transfer(height=1.3 * u.m, profile=vertical)
    pd.testing.assert_frame_equal(
        solution.drop_contributions, fresh.drop_contributions, check_exact=True
    )
    assert solution.correction_summary.index.tolist() == ["g", "c_atm", "c_height"]


def test_reprocessing_screens_before_height_transfer():
    # Every source value is one sigma from the mean. After transfer the
    # two drops at 1 m would exceed 1.2 sigma in the combined group.
    data = occupation().data.iloc[:6].copy()
    data["g"] = [0.0, 2.0] * 3
    data["h_eff"] = [0.5] * 4 + [1.0] * 2
    original = GABLProject(data=data).reprocess(reject_by="azimuth", sigma=1.2)
    solution = original.transfer(height=1 * u.m, profile=profile(), height_datum="mark")
    solution.reprocess()

    assert solution.drop_contributions.accepted.all()
    assert solution.occupation.final.accepted.item() == 6


def test_profile_requires_explicit_datum_and_valid_station():
    project = occupation()
    project.meta.clear()
    with pytest.raises(ValueError, match="datum"):
        project.transfer(height=1 * u.m, profile=profile())

    for key, value in [("height_datum", "floor"), ("station", "B")]:
        invalid = VerticalGravityProfile(
            [0, -100],
            **{"station": "A", "height_datum": "mark", key: value},
            height_range=(0, 1),
        )
        with pytest.raises(ValueError, match=r"datum|station"):
            project.transfer(height=1 * u.m, profile=invalid, height_datum="mark")
    assert (
        project.transfer(height=1 * u.m, profile=profile(), height_datum="mark").gravity
        is not None
    )


@pytest.mark.parametrize("limits", [None, (0.4, 0.9), (0.6, 1)])
def test_extrapolation_requires_opt_in(limits):
    project = occupation()
    before = project.occupation.final.copy()
    vertical = profile(height_range=limits)
    with pytest.raises(ValueError, match="coverage"):
        project.transfer(height=1 * u.m, profile=vertical)
    pd.testing.assert_frame_equal(project.occupation.final, before)

    trial = project.transfer(height=1 * u.m, profile=vertical, allow_extrapolation=True)
    assert trial.drop_contributions.extrapolated.iloc[0]
    assert trial.drop_contributions.extrapolated.iloc[2] == (limits != (0.6, 1))


@pytest.mark.parametrize("height", [1, np.nan * u.m, 1 * u.s, [1, 2] * u.m])
def test_invalid_target(height):
    with pytest.raises((ValueError, TypeError)):
        occupation().transfer(height=height, profile=profile())


@pytest.mark.parametrize(
    "coefficients,limits", [([1], (0, 1)), ([0, np.inf], (0, 1)), ([0, 1], (1, 0))]
)
def test_invalid_profile(coefficients, limits):
    with pytest.raises(ValueError):
        profile(coefficients, height_range=limits)


def test_inconsistent_or_duplicate_transfer_fails():
    project = occupation()
    project.data.iloc[0, project.data.columns.get_loc("h_eff")] = 0.6
    with pytest.raises(ValueError, match="Recalculate"):
        project.transfer(height=1 * u.m, profile=profile())
    project.set_correction("c_height", 1.0)
    with pytest.raises(RuntimeError, match="Process"):
        project.transfer(height=1 * u.m, profile=profile())
    project.reprocess()
    with pytest.raises(ValueError, match="c_height"):
        project.transfer(height=1 * u.m, profile=profile())


def test_transfer_report_retains_geometry_and_profile(tmp_path, monkeypatch):
    solution = occupation().transfer(height=1 * u.m, profile=profile())
    monkeypatch.chdir(tmp_path)
    with pd.option_context("display.float_format", None):
        solution.report()

    for filename in (
        "drops.txt",
        "set.txt",
        "seances.txt",
        "azimuths.txt",
        "final.txt",
    ):
        contents = (tmp_path / filename).read_text()
        assert "h_eff" in contents and "reference_height_m" in contents
    assert "c_height" in (tmp_path / "drops.txt").read_text()
    info = json.loads((tmp_path / "ocean_loading.json").read_text())["height_transfer"]
    assert info["station"] == "A"
    assert info["height_datum"] == "mark"
    assert info["reference_height_m"] == 1
    assert info["coefficients_uGal_ascending_powers_of_m"] == [0, -100]
