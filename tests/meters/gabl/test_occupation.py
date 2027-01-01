"""Recover gravity from a synthetic GABL occupation with time-varying tides."""

import json
from datetime import datetime, timedelta
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
from thegeodesy import u

from gmeterpy.io import read_prolet
from gmeterpy.meters.freefall import FreeFallDrop
from gmeterpy.meters.gabl import GABLProject, corrections
from gmeterpy.models import VerticalGravityProfile
from gmeterpy.models.ocean_loading import OceanLoadingHarmonics

START = datetime(2025, 1, 1, 12)
GRAVITY = 981_000_000.0  # µGal


def tidal_effects(seconds):
    """Synthetic solid Earth and ocean loading effects on observed gravity (µGal)."""
    phase = 2 * np.pi * seconds / 86400
    return 100 * np.sin(2 * phase), 5 * np.cos(phase)


def make_occupation(we_shift):
    # Session, azimuth, series number, mean offset and standard error (µGal).
    # Series numbering restarts on returning to north.
    series = [
        ("north_1", "n", 1, 6, 1),
        ("south", "s", 1, -7, 1),
        ("south", "s", 2, 3, 2),
        ("east", "e", 1, -1 + we_shift, 1),
        ("east", "e", 2, 14 + we_shift, 2),
        ("west", "w", 1, -8 + we_shift, 1),
        ("west", "w", 2, 12 + we_shift, 2),
        ("north_2", "n", 1, 11, 2),
    ]
    drops = []
    offsets = []
    t = np.linspace(0, 0.2, 101)  # seconds within a drop
    for hour, (session, azimuth, number, mean, sem) in enumerate(series):
        # Five drops on either side at ±3 SEM give exactly the specified
        # sample SEM. The rising tide masks the first series' outlier.
        deviations = [-3 * sem] * 5 + [3 * sem] * 5 + [35 if hour == 0 else 1000]
        for nn, deviation in enumerate(deviations, start=1):
            seconds = 3600 * hour + 15 + 30 * (nn - 1)
            solid, ocean = tidal_effects(seconds)
            offset = mean + deviation
            offsets.append(offset)
            g = GRAVITY + offset + solid + ocean
            distance = 0.45 * t + 0.5 * (g * 1e-8) * t**2
            meta = {
                "time": START + timedelta(seconds=seconds),
                "seance": session,
                "azimuth": azimuth,
                "series": number,
                "nn": nn,
                "accepted": True,
                "meter_height": 0.9,
                "lat": 48,
                "lon": 15,
                "height": 250,
                "xp": 0,
                "yp": 0,
                "pres": 750,
                "temp": 20,
            }
            drops.append(FreeFallDrop(t, distance, meta=meta))

    # The trajectories contain no other environmental or propagation effects.
    project = GABLProject(drops, corrections={})
    project.proc_drops()
    return project, series, offsets


def apply_tide_corrections(project):
    # Supply signed corrections on a one-minute grid. All drops fall between
    # samples, 15 or 45 seconds after the minute.
    grid = pd.date_range(START, periods=8 * 60 + 1, freq="min")
    solid, ocean = tidal_effects((grid - START).total_seconds())
    project.set_correction("c_tide", pd.Series(-solid, index=grid))
    project.set_correction("c_ocean", pd.Series(-ocean, index=grid))


def test_transfer_preserves_fit_ids_and_effective_heights():
    project, _, _ = make_occupation(we_shift=0)
    project.data["station"] = "A"
    apply_tide_corrections(project)
    project.reprocess()
    profile = VerticalGravityProfile(
        [0, -310], station="A", height_datum="mark", height_range=(0, 1.5)
    )

    solution = project.transfer(height=1.3 * u.m, profile=profile, height_datum="mark")
    rows = solution.drop_results
    pd.testing.assert_series_equal(rows.id, project.drop_results.id)
    pd.testing.assert_series_equal(rows.accepted, project.drop_results.accepted)
    np.testing.assert_array_equal(rows.h_eff, project.data.h_eff)
    np.testing.assert_allclose(
        rows.c_height, -310 * (1.3 - rows.h_eff), rtol=0, atol=1e-13
    )
    assert solution.fit_for(rows.id.iloc[0]).results["g0"] == rows.g.iloc[0]
    assert abs(
        solution.correction_summary.sum() - solution.gravity.magnitude
    ) <= 8 * np.spacing(GRAVITY)
    solution.data["h_eff"] += 0.01
    with pytest.raises(ValueError, match="Recalculate"):
        _ = solution.drop_results


def test_filter_includes_prior_rejections_in_limits():
    project, _, _ = make_occupation(we_shift=0)
    first = project.data.seance == "north_1"
    # Both fours are within 2.5 sigma together. Excluding the previously
    # rejected four from the calculation would reject the other one too.
    project.data.loc[first, "g_result"] = [0.0] * 9 + [4.0, 4.0]
    project.data.loc[first & (project.data.nn == 11), "accepted"] = False

    project.filter(sigma=2.5)
    rows = project.data.loc[project.data.seance == "north_1"]
    assert rows.accepted.tolist() == [True] * 10 + [False]
    assert len(project.get_drops(seance="north_1")) == 10


def test_rescreen_after_replacing_a_correction(tmp_path, monkeypatch):
    project, _, _ = make_occupation(we_shift=0)
    apply_tide_corrections(project)
    manual = (project.data.seance == "south") & (project.data.nn == 1)
    project.data.loc[manual, "accepted"] = False
    project.filter().mean()
    project._set.proc()
    previous = project._set
    assert len(project.get_drops()) == 78

    with pytest.raises(ValueError, match="one c_tide"):
        project.set_correction("c_tide", [1, 2])
    assert project._set is previous
    assert len(project.get_drops()) == 78

    project.set_correction("c_tide", 0)
    assert len(project.get_drops()) == 86
    assert project.data.loc[~project.data.accepted, "nn"].tolist() == [1, 1]
    rows = project.drop_results
    assert rows.loc[~rows.accepted, "id"].tolist() == [("south", 1, 1), ("south", 2, 1)]
    with pytest.raises(RuntimeError, match="filter"):
        project.mean()

    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="process"):
        project.report()
    assert not list(tmp_path.glob("*.txt"))

    project.reprocess()
    assert len(project.get_drops(seance="north_1")) == 11
    assert project.group_means.loc[("north_1", "n", 1), "rejected"] == 0
    assert len(project.get_drops(seance="south")) == 18
    assert project.occupation.final.accepted.item() == 79


def test_reprocess_reconsiders_automatic_exclusions_only():
    project, _, _ = make_occupation(we_shift=0)
    apply_tide_corrections(project)
    manual = (project.data.seance == "north_1") & (project.data.nn == 1)
    project.data.loc[manual, "accepted"] = False
    project.reprocess()
    assert project.occupation.final.accepted.item() == 79
    before = project.drop_contributions
    assert (before.loc[before.nn == 11, "weight"] == 0).all()

    # With 11 finite drops per series none can be outside four sigma.
    project.reprocess(sigma=4, mean_by="seance")

    rows = project.drop_results
    assert rows.loc[~rows.accepted, "id"].tolist() == [("north_1", 1, 1)]
    assert len(project.get_drops()) == project.occupation.final.accepted.item() == 87
    assert project.group_means.index.names == ["azimuth", "seance"]
    after = project.drop_contributions
    pd.testing.assert_series_equal(after.id, before.id)
    assert (after.loc[after.nn == 11, "weight"] > 0).all()
    assert after.loc[~after.accepted, "weight"].item() == 0
    # South now has a single group of 22 drops across both series.
    assert (after.loc[after.azimuth == "s", "weight"] == 1 / 88).all()

    project.set_correction("offset", 1.0)
    project.reprocess()

    pd.testing.assert_series_equal(project.drop_results.accepted, rows.accepted)
    assert project.group_means.index.names == ["azimuth", "seance"]


def test_reprocess_remembers_independent_filter_and_mean_settings():
    project, _, _ = make_occupation(we_shift=0)
    apply_tide_corrections(project)
    keys = ["seance", "series"]
    project.filter(by=keys, sigma=4).mean(by="azimuth", corrections=False)
    expected = project.group_means.copy()
    assert project.drop_contributions is None
    assert project.correction_summary is None

    keys.clear()
    project.reprocess()

    pd.testing.assert_frame_equal(project.group_means, expected, check_exact=True)
    assert project.occupation.final.accepted.item() == 88
    assert project.occupation.seances is None
    assert (project.drop_contributions.weight == 1 / 88).all()
    assert project.correction_summary.index.tolist() == ["g", "c_tide", "c_ocean"]


def test_failed_reprocess_retains_fits_results_and_settings():
    project, _, _ = make_occupation(we_shift=0)
    apply_tide_corrections(project)
    # Only two drops remain in the first series. Lowering the limit
    # rejects one of them, so that series would have no sample error.
    manual = (project.data.seance == "north_1") & (project.data.nn <= 9)
    project.data.loc[manual, "accepted"] = False
    project.reprocess(sigma=4, mean_by="azimuth")
    before = project.data.copy()
    accepted = project.get_drops()
    means = project.group_means
    final = project.occupation.final
    contributions = project.drop_contributions

    with pytest.raises(ValueError, match=r"north_1.*one accepted drop"):
        project.reprocess(sigma=3, mean_by="series")

    pd.testing.assert_frame_equal(project.data, before, check_exact=True)
    assert project.get_drops() == accepted
    assert project.group_means is means
    assert project.occupation.final is final
    pd.testing.assert_frame_equal(
        project.drop_contributions, contributions, check_exact=True
    )

    project.reprocess()

    pd.testing.assert_frame_equal(project.data, before, check_exact=True)
    pd.testing.assert_frame_equal(project.group_means, means, check_exact=True)
    pd.testing.assert_frame_equal(project.occupation.final, final, check_exact=True)


def test_drop_flags_follow_individual_fits_at_repeated_epochs():
    project, _, _ = make_occupation(we_shift=0)
    # Put the first series in reverse order at a shared epoch. Only the
    # first row in this order is outside the screening limits.
    data = project.data.sort_index(ascending=False)
    first = (data.seance == "north_1").to_numpy()
    data.index = data.index.where(~first, pd.Timestamp(START))
    project.data = data
    project.set_correction("c_tide", np.where(first & (data.nn == 11), 1000.0, 0.0))

    project.filter()
    project.refresh_corrections()
    accepted = project.get_drops(seance="north_1")
    assert [drop.model._meta["nn"] for drop in accepted] == list(range(1, 11))

    project.del_correction("c_tide")
    project.reprocess()
    assert len(project.get_drops(seance="north_1")) == 11


def test_contributions_follow_fits_when_labels_and_row_order_change():
    project, _, _ = make_occupation(we_shift=0)
    assert project.drop_contributions is None
    # Keep original inventory IDs through a relabelling. Give drops of
    # different weights, including exclusions, the same observation time.
    project.data.loc[project.data.seance == "north_1", "series"] = 9
    project.data.index = pd.DatetimeIndex([START] * len(project.data))
    project.set_correction("offset", -1.0)
    project.set_correction("c_old", 12.0)
    project.del_correction("c_old", drop=False)
    project.reprocess()
    before = project.drop_contributions
    relabelled = before.loc[before.series == 9]
    assert relabelled.id.tolist() == [("north_1", 1, nn) for nn in range(1, 12)]
    assert before.weight.nunique() > 2

    project.data = project.data.iloc[::-1].copy()
    rows = project.drop_contributions
    summary = project.correction_summary

    pd.testing.assert_frame_equal(
        rows, before.iloc[::-1].reset_index(drop=True), check_exact=True
    )
    pd.testing.assert_frame_equal(
        rows[project.drop_results.columns], project.drop_results, check_exact=True
    )
    assert "c_old" in project.data and "c_old" not in rows
    assert summary.index.tolist() == ["g", "offset"]
    assert summary["offset"] == pytest.approx(-1, abs=1e-15)

    rows.loc[:, ["g", "weight"]] = 0.0
    summary.loc["offset"] = 123.0
    assert project.drop_contributions.g.iloc[0] == before.g.iloc[-1]
    assert project.drop_contributions.weight.sum() == pytest.approx(1, abs=1e-15)
    assert project.correction_summary["offset"] == pytest.approx(-1, abs=1e-15)


@pytest.mark.parametrize("failure", ["missing", "duplicate", "float"])
def test_fitted_rows_must_match_original_drops(failure):
    project, _, _ = make_occupation(we_shift=0)
    if failure == "missing":
        project.data = project.data.iloc[1:].copy()
    elif failure == "duplicate":
        project.data.loc[project.index[0], "_drop_index"] = 1
    else:
        project.data["_drop_index"] = project.data["_drop_index"].astype(float)

    with pytest.raises(ValueError, match="one GABL row per fitted drop"):
        project.mean()
    with pytest.raises(ValueError, match="one GABL row per fitted drop"):
        _ = project.drop_results


def test_deliberate_split_preserves_only_the_selected_fits():
    project, _, _ = make_occupation(we_shift=0)
    apply_tide_corrections(project)
    project.filter().mean()
    project._set.proc()

    groups = project.split("seance")

    assert len(groups) == 5
    for group in groups:
        assert group.occupation is None
        assert group.drop_contributions is None
        group.reprocess()
        final = group.occupation.final.iloc[0]
        assert final.accepted == len(group.get_drops())
        assert final.accepted + final.rejected == len(group.get_drops(accepted=False))
        assert group.drop_contributions.weight.sum() == pytest.approx(1, abs=1e-15)
    assert len(project.get_drops()) == 80


def test_duplicate_drop_numbers_are_distinct_from_repeated_times():
    project, _, _ = make_occupation(we_shift=0)
    project.data.loc[project.index[1], "nn"] = 1

    with pytest.raises(ValueError, match="Duplicate GABL drop number"):
        project.filter()


@pytest.mark.parametrize("edit", ["flag", "swap", "total"])
def test_report_checks_acceptance_before_replacing_any_file(
    tmp_path, monkeypatch, edit
):
    project, _, _ = make_occupation(we_shift=0)
    apply_tide_corrections(project)
    project.filter().mean()
    project._set.proc()
    if edit == "total":
        project._set._final.loc[0, "rejected"] -= 1
    else:
        project.data.loc[project.index[0], "accepted"] = False
    if edit == "swap":
        # Replacing one drop with another leaves all group counts intact.
        project.data.loc[project.index[10], "accepted"] = True
    monkeypatch.chdir(tmp_path)
    previous = tmp_path / "drops.txt"
    previous.write_text("previous report")

    with pytest.raises(ValueError, match="counts" if edit == "total" else "decisions"):
        project.report()

    assert previous.read_text() == "previous report"
    assert list(tmp_path.iterdir()) == [previous]


def test_report_counts_rejected_sessions_without_averaging_them(tmp_path, monkeypatch):
    project, _, _ = make_occupation(we_shift=0)
    apply_tide_corrections(project)
    project.data.loc[project.data.azimuth != "n", "accepted"] = False
    project.filter().mean()
    project._set.proc()

    rows = project.drop_contributions
    assert (rows.loc[rows.azimuth != "n", "weight"] == 0).all()
    assert rows.loc[rows.azimuth == "n", "weight"].sum() == pytest.approx(1, abs=1e-15)

    monkeypatch.chdir(tmp_path)
    with pd.option_context("display.float_format", None):
        project.report()

    result = pd.read_csv(tmp_path / "final.txt", sep=r"\s+", index_col=0).iloc[0]
    assert (result["set"], result.accepted, result.rejected) == (2, 20, 68)
    assert result.g_result == pytest.approx(GRAVITY + 7, abs=0.01)
    for file in ("set.txt", "seances.txt"):
        assert "south" in (tmp_path / file).read_text()
    report = (tmp_path / "azimuths.txt").read_text()
    assert "Incomplete N-S pair. Only N contributes." in report
    assert "W-E pair has no accepted drops." in report
    assert "Welch" not in report

    plots = project.plot_residuals()
    assert [name for name, _ in plots] == ["n_north_1_1", "n_north_2_1"]


def test_ocean_report_follows_replacement_and_removal(tmp_path, monkeypatch):
    project, _, _ = make_occupation(we_shift=0)
    site = OceanLoadingHarmonics(
        point="Test",
        latitude_deg=np.int64(48),
        longitude_deg=15,
        height_above_sea_m=250,
        model="Synthetic",
        method="Example",
        mass_policy="native",
        constituents=("M2",),
        coefficients_uGal=(1 - 2j,),
        source_sha256=(("/local/a/m2.nc", "a" * 64), (r"C:\local\b\m2.nc", "b" * 64)),
        attribution=("Example source",),
    )
    project.set_correction(
        "c_ocean",
        corrections.ocean_loading,
        time="time",
        latitude="lat",
        longitude="lon",
        elevation="height",
        harmonics=site,
    )
    monkeypatch.chdir(tmp_path)

    def report():
        project.filter().mean()
        project._set.proc()
        with pd.option_context("display.float_format", None):
            project.report()
        return json.loads((tmp_path / "ocean_loading.json").read_text(encoding="utf-8"))

    first = report()
    assert first["source"] == "harmonics"
    assert first["source_sha256"] == {"m2.nc": "a" * 64, "m2.nc (2)": "b" * 64}
    assert dict(site.source_sha256) == project.metadata("c_ocean")["source_sha256"]
    assert first["coefficients_uGal"] == [[1, -2]]
    assert first["attribution"] == ["Example source"]
    assert first["instrument_minus_utc_hours"] is None

    prediction = project.quantity("c_ocean")
    project.del_correction("c_ocean", drop=False)
    assert "c_ocean" in project.data
    omitted = report()
    assert omitted["source"] == "omitted"
    assert "point" not in omitted

    project.set_correction("c_ocean", prediction)
    supplied = report()
    assert supplied["source"] == "supplied"
    assert "coefficients_uGal" not in supplied

    project.set_correction("c_ocean", pd.Series(0.0, index=project.index, name="ocean"))
    supplied = report()
    assert supplied["source"] == "supplied"
    assert "coefficients_uGal" not in supplied


def test_prolet_report_identifies_original_samples_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project, _, _ = make_occupation(we_shift=0)
    raw = b"20250101 120000 120 100 20\r\n20250101 200000 120 100 20\r\n"
    path = tmp_path / "tide.dat"
    path.write_bytes(raw)
    samples = read_prolet(path, "ocean")
    body = read_prolet(path, "solid", ocean_loading="separate")
    path.unlink()

    project.set_correction("c_tide", body)
    project.del_correction("c_tide", drop=False)
    project.set_correction("c_tide", "c_tide")

    for edited in (False, True):
        if edited:
            samples.iloc[0] += 1
        project.set_correction("c_ocean", samples)
        project.filter().mean()
        project._set.proc()
        with pd.option_context("display.float_format", None):
            project.report()

        result = json.loads(
            (tmp_path / "ocean_loading.json").read_text(encoding="utf-8")
        )
        assert result["body_tide"]["source"] == "prolet"
        assert result["body_tide"]["ocean_loading"] == "separate"
        assert result["body_tide"]["source_sha256"] == {
            "prolet": sha256(raw).hexdigest()
        }
        if edited:
            assert result["source"] == "supplied"
            assert "source_sha256" not in result
        else:
            assert result["source"] == "prolet"
            assert result["source_sha256"] == {"prolet": sha256(raw).hexdigest()}


def test_modelled_occupation_and_report(tmp_path, monkeypatch):
    project, _, _ = make_occupation(we_shift=0)
    project.add_quantity_column("xp", 120 * u.mas)
    project.set_correction("c_ocean", -2.0)
    station = dict(
        time="time", latitude="lat", longitude="lon", ellipsoidal_height=280 * u.m
    )

    project.set_correction("c_tide", corrections.solid_earth_tide, **station)
    project.set_correction("c_polar", corrections.polar_motion, **station)
    project.filter().mean()
    project._set.proc()

    rows = project.data
    expected = rows.g - 2.0 + rows.c_tide + rows.c_polar
    np.testing.assert_array_equal(rows.g_result, expected)
    means = project._set._data
    groups = rows.loc[rows.accepted].groupby(["seance", "azimuth", "series"])
    for key in ("g_result", "c_tide", "c_ocean", "c_polar", "xp", "yp"):
        pd.testing.assert_series_equal(means[key].sort_index(), groups[key].mean())

    final = project._set._final.iloc[0]
    assert final.accepted == len(project.get_drops())
    assert final.accepted + final.rejected == len(rows)
    assert np.isfinite(final.g_result)

    monkeypatch.chdir(tmp_path)
    with pd.option_context("display.float_format", None):
        project.report()
    report = (tmp_path / "drops.txt").read_text()
    assert {"c_ocean", "c_tide", "c_polar"} <= set(report.splitlines()[0].split())
    assert f"{rows.xp.iloc[0]:.4f}" in report
    assert f"{rows.yp.iloc[0]:.4f}" in report

    project.del_correction("c_polar")
    project.filter().mean()
    np.testing.assert_allclose(project._set._data.xp, 0.120)
    np.testing.assert_array_equal(project.data.xp, 120)


@pytest.mark.parametrize(
    ("we_shift", "passes", "expected_error"),
    [(0, True, np.sqrt(30) / 2), (40, False, np.sqrt(30 + 38**2) / 2)],
    ids=["consistent-directions", "discrepant-directions"],
)
def test_occupation_with_tides(we_shift, passes, expected_error):
    project, series, offsets = make_occupation(we_shift)
    apply_tide_corrections(project)

    data = project.data.sort_index()
    solid, ocean = tidal_effects((data.index - START).total_seconds())
    # Allow for round-off in the trajectory fits before removing the tides.
    np.testing.assert_allclose(
        data.g - GRAVITY, solid + ocean + offsets, rtol=0, atol=0.0001
    )
    # Linear interpolation error is bounded by max|f''| * (60 s)² / 8.
    np.testing.assert_allclose(data.c_tide, -solid, rtol=0, atol=0.001)
    np.testing.assert_allclose(data.c_ocean, -ocean, rtol=0, atol=0.000012)
    np.testing.assert_allclose(data.g_result - GRAVITY, offsets, rtol=0, atol=0.001)

    first = data.g.iloc[:11].to_numpy()
    assert abs(first[-1] - first.mean()) < 3 * first.std()
    project.filter().mean()
    rejected = project.data.loc[~project.data.accepted, ["seance", "series", "nn"]]
    assert list(rejected.itertuples(index=False, name=None)) == [
        (session, number, 11) for session, _, number, _, _ in series
    ]

    occupation = project._set
    assert len(occupation._data) == len(series)
    for session, azimuth, number, mean, sem in series:
        row = occupation._data.loc[session, azimuth, number]
        assert (row.accepted, row.rejected) == (10, 1)
        assert abs(row.g_result - GRAVITY - mean) < 0.001
        assert abs(row.err - sem) < 0.001

    occupation.proc()
    # The two north sessions each have a single series numbered 1.
    sessions = occupation._seances
    assert len(sessions) == 5
    assert abs(sessions.loc[("n", "north_1"), "g_result"] - GRAVITY - 6) < 0.001
    assert abs(sessions.loc[("n", "north_2"), "g_result"] - GRAVITY - 11) < 0.001
    # A one-series session retains the original drop scatter and SEM.
    for session in ("north_1", "north_2"):
        original = occupation._data.loc[session, "n", 1]
        assert sessions.loc[("n", session), "stdev"] == original.stdev
        assert sessions.loc[("n", session), "err"] == original.err

    # SEMs of 1 and 2 give weights in the ratio 4:1. The weighted scatter
    # gives an azimuth error of 2/5 of the difference between series means.
    azimuths = occupation._azimuths.set_index("azimuth").loc[["n", "s", "e", "w"]]
    np.testing.assert_allclose(
        azimuths.g_result - GRAVITY,
        [7, -5, 2 + we_shift, -4 + we_shift],
        rtol=0,
        atol=0.001,
    )
    np.testing.assert_allclose(azimuths.err, [2, 4, 6, 8], rtol=0, atol=0.001)
    np.testing.assert_allclose(azimuths.stdev, azimuths.err * np.sqrt(2))

    # Opposite azimuths and then the two directions have equal weights.
    pairs = occupation._directions.set_index("azimuth").loc[["ns", "we"]]
    np.testing.assert_allclose(
        pairs.g_result - GRAVITY, [1, -1 + we_shift], rtol=0, atol=0.001
    )
    np.testing.assert_allclose(pairs.err, [np.sqrt(5), 5], rtol=0, atol=0.001)
    np.testing.assert_allclose(
        pairs.stdev, np.array([12, 6]) / np.sqrt(2), rtol=0, atol=0.001
    )

    # A failed Welch test adds the squared 38 µGal discrepancy to the
    # sum of the two directional variances before averaging.
    assert occupation._t_test[-1] == passes
    final = occupation._final.iloc[0]
    assert (final.accepted, final.rejected) == (80, 8)
    assert abs(final.g_result - GRAVITY - we_shift / 2) < 0.001
    assert abs(final.err - expected_error) < 0.001

    # Both Welch outcomes retain the same averaging rule. Allow eight
    # floating-point spacings at full gravity for the different sum orders.
    rows = project.drop_contributions
    np.testing.assert_allclose(
        rows.groupby("azimuth").weight.sum(), 0.25, rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(
        [rows.contribution.sum(), project.correction_summary.sum()],
        final.g_result,
        rtol=0,
        atol=8 * np.spacing(GRAVITY),
    )


@pytest.mark.parametrize(
    ("by", "sets"), [(None, 8), (["azimuth"], 4)], ids=["series", "azimuth"]
)
def test_occupation_reports(tmp_path, monkeypatch, by, sets):
    project, _, _ = make_occupation(we_shift=0)
    apply_tide_corrections(project)
    project.filter().mean(by=by)
    project._set.proc()

    monkeypatch.chdir(tmp_path)
    with pd.option_context("display.float_format", None):
        project.report()

    files = {"drops.txt", "set.txt", "azimuths.txt", "final.txt"}
    if by is None:
        files.add("seances.txt")
        sessions = (tmp_path / "seances.txt").read_text().split()
        assert {"north_1", "north_2"} <= set(sessions)
    assert {path.name for path in tmp_path.glob("*.txt")} == files

    for name in ("drops.txt", "set.txt"):
        columns = (tmp_path / name).read_text().splitlines()[0].split()
        assert {"c_tide", "c_ocean", "g_result", "accepted"} <= set(columns)

    summary = tmp_path / "final.txt"
    azimuths = (tmp_path / "azimuths.txt").read_text()
    assert "Welch's t-test" in azimuths
    assert azimuths.endswith(summary.read_text())

    reported = pd.read_csv(summary, sep=r"\s+", index_col=0).iloc[0]
    assert (reported["set"], reported.accepted, reported.rejected) == (sets, 80, 8)
    # Both gravity and its reported error are rounded to 0.01 µGal.
    final = project._set._final.iloc[0]
    assert abs(reported.g_result - final.g_result) <= 0.005
    assert abs(reported.err - final.err) <= 0.005


def test_rescreen_keeps_boundary_drop_after_outlier():
    project, _, _ = make_occupation(we_shift=0)
    first = project.data.seance == "north_1"
    project.data.loc[first, "g_result"] = [GRAVITY] * 9 + [
        GRAVITY + 0.05,
        GRAVITY + 200,
    ]

    project.filter(sigma=3.0)

    assert project.data.loc[first, "accepted"].tolist() == [True] * 10 + [False]
    assert len(project.get_drops(seance="north_1")) == 10
