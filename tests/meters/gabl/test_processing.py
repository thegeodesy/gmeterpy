"""GABL occupation processing from reviewed drops, without trajectory fits."""

import numpy as np
import pandas as pd
import pytest

from gmeterpy.meters.gabl import core, processing


def reviewed_drops(series):
    rows = []
    for session, azimuth, number, mean, sem in series:
        # The two accepted drops give the specified mean and sample SEM.
        for offset, accepted in [(-sem, True), (sem, True), (1000, False)]:
            rows.append(
                {
                    "seance": session,
                    "azimuth": azimuth,
                    "series": number,
                    "g_result": mean + offset,
                    "accepted": accepted,
                }
            )
    data = pd.DataFrame(
        rows, index=pd.date_range("2025-01-01", periods=len(rows), freq="min")
    )
    data["time"] = data.index
    data["doy"] = 1
    data["year"] = 2025
    data["c_tide"] = np.arange(len(data))
    data[["xp", "yp", "pres", "temp", "h_eff", "v0"]] = [0, 0, 750, 20, 0.8, 0.45]
    return data


def test_reviewed_table_cannot_combine_stations():
    project = core.GABLProject(corrections={})
    project.data = reviewed_drops([("first", "n", 1, 0, 1), ("second", "s", 1, 2, 1)])
    project.data["lat"] = np.repeat([48.0, 49.0], 3)

    with pytest.raises(ValueError, match="latitude"):
        project.mean()


@pytest.mark.parametrize(
    "column, value",
    [
        ("azimuth", None),
        ("azimuth", "NE"),
        ("seance", " "),
        ("series", np.nan),
        ("accepted", None),
    ],
)
def test_invalid_reviewed_drops_cannot_disappear(column, value):
    drops = reviewed_drops([("north", "n", 1, 0, 1), ("south", "s", 1, 10, 1)])
    drops[column] = drops[column].astype(object)
    drops.loc[drops.index[-1], column] = value  # Already rejected.
    project = core.GABLProject(corrections={})
    project.data = drops

    with pytest.raises(ValueError, match=column):
        project.filter()
    with pytest.raises(ValueError, match=column):
        processing.aggregate_drops(drops, by=["azimuth"])


def test_one_session_cannot_mix_azimuths():
    drops = reviewed_drops([("same", "n", 1, 0, 1), ("same", "s", 2, 10, 1)])

    with pytest.raises(ValueError, match="same"):
        processing.aggregate_drops(drops)


@pytest.mark.parametrize("sigma", [-1, 0, np.nan, np.inf])
def test_invalid_limit_does_not_change_acceptance(sigma):
    project = core.GABLProject(corrections={})
    project.data = reviewed_drops([("north", "n", 1, 0, 1)])
    original = project.data.copy()

    with pytest.raises(ValueError, match="sigma"):
        project.filter(sigma=sigma)

    pd.testing.assert_frame_equal(project.data, original)


@pytest.mark.parametrize(
    ("setting", "value"),
    [("sigma", 0), ("sigma", np.nan), ("reject_by", "time"), ("mean_by", "nn")],
)
def test_invalid_reprocessing_settings_preserve_occupation(setting, value):
    project = core.GABLProject(corrections={})
    project.data = reviewed_drops([("north", "n", 1, 0, 1)])
    project.reprocess()
    original = project.occupation.final

    with pytest.raises(ValueError, match=setting):
        project.reprocess(**{setting: value})

    assert project.occupation.final is original


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_drops_never_enter_clipping_limits(value):
    project = core.GABLProject(corrections={})
    rows = reviewed_drops([("north", "n", 1, 0.0, 1), ("south", "s", 1, 10.0, 1)])
    rows.loc[~rows.accepted, "g_result"] = value
    rows.loc[rows.index[-1], "accepted"] = True
    project.data = rows

    with pytest.raises(ValueError, match="finite"):
        project.mean()

    project.filter().mean()
    project._set.proc()

    assert project.data.accepted.tolist() == [True, True, False] * 2
    assert project.data._sigma_rejected.tolist() == [False] * 5 + [True]
    final = project._set._final.iloc[0]
    assert (final.g_result, final.accepted, final.rejected) == (5, 4, 2)


@pytest.mark.parametrize("by", [None, ["azimuth", "seance"], ["azimuth"]])
def test_counts_survive_fully_rejected_groups_and_directions(by):
    drops = reviewed_drops(
        [
            ("north", "n", 1, 6, 2),
            ("north", "n", 2, 999, 1),
            ("south", "s", 1, 100, 1),
            ("east", "e", 1, -100, 1),
        ]
    )
    drops.loc[drops.index[3:], "accepted"] = False
    drops.loc[~drops.accepted, "pres"] = 1234
    means = processing.aggregate_drops(drops, by=by)
    result = processing.process_occupation(means)

    for table in (
        means,
        result.seances,
        result.azimuths,
        result.directions,
        result.final,
    ):
        if table is None:
            continue
        assert (table.accepted.sum(), table.rejected.sum()) == (2, 10)
        empty = table.loc[table.accepted == 0]
        assert empty[["g_result", "err", "time"]].isna().all().all()
    assert result.directions.set_index("azimuth").azimuths.to_dict() == {
        "ns": 1,
        "we": 0,
    }
    assert result.t_test is None
    final = result.final.iloc[0]
    assert (final.g_result, final.err, final.pres) == (6, 2, 750)
    assert final.time == drops.index[0] + pd.Timedelta(seconds=30)
    assert (final["set"], final.azimuths) == (1, 1)


def test_all_rejected_has_counts_but_no_occupation():
    project = core.GABLProject(corrections={})
    project.data = reviewed_drops([("north", "n", 1, 0, 1)])
    project.data["g_result"] = np.nan

    project.filter().mean()

    assert not project.data.accepted.any()
    assert project._set._data.rejected.item() == 3
    with pytest.raises(ValueError, match="No accepted"):
        project._set.proc()


def test_singleton_identifies_group_and_can_be_regrouped_explicitly():
    drops = reviewed_drops([("north", "n", 1, 0, 1), ("north", "n", 2, 10, 1)])
    drops.loc[drops.index[4], "accepted"] = False

    with pytest.raises(ValueError, match=r"north.*one accepted drop"):
        processing.process_occupation(processing.aggregate_drops(drops))

    result = processing.process_occupation(
        processing.aggregate_drops(drops, by="azimuth")
    )
    assert result.final.accepted.item() == 3
    assert result.final.g_result.item() == 3


@pytest.mark.parametrize("error", [0, -1, np.nan, np.inf])
def test_invalid_uncertainty_must_not_enter_weighting(error):
    drops = reviewed_drops([("north", "n", 1, 0, 1), ("north", "n", 2, 10, 1)])
    means = processing.aggregate_drops(drops)
    means.loc[("north", "n", 2), "err"] = error

    with pytest.raises(ValueError, match=r"north.*standard error"):
        processing.process_occupation(means)


@pytest.mark.parametrize("column", ["err", "g_result"])
def test_missing_nullable_estimate_cannot_propagate(column):
    drops = reviewed_drops([("north", "n", 1, 0, 1)])
    means = processing.aggregate_drops(drops)
    means[column] = pd.array([pd.NA], dtype="Float64")

    with pytest.raises(ValueError, match="finite gravity"):
        processing.process_occupation(means)


@pytest.mark.parametrize("value", [np.nan, -1, 1.5])
def test_invalid_drop_counts(value):
    drops = reviewed_drops([("north", "n", 1, 0, 1)])
    means = processing.aggregate_drops(drops)
    means["rejected"] = value

    with pytest.raises(ValueError, match="counts"):
        processing.process_occupation(means)


def test_invalid_azimuth_in_supplied_means_cannot_be_lost():
    drops = reviewed_drops([("north", "n", 1, 0, 1), ("south", "s", 1, 10, 1)])
    means = processing.aggregate_drops(drops).rename(
        index={"s": "other"}, level="azimuth"
    )

    with pytest.raises(ValueError, match="azimuth"):
        processing.process_occupation(means)


def test_two_drop_directions_retain_welch_decision_without_legacy_critical_value():
    drops = reviewed_drops([("north", "n", 1, 0, 1), ("west", "w", 1, 10, 1)])

    result = processing.process_occupation(processing.aggregate_drops(drops))

    assert result.directions.azimuths.tolist() == [1, 1]
    assert result.final.azimuths.item() == 2
    statistic, p_value, critical, df, passed = result.t_test
    assert statistic == pytest.approx(-10 / np.sqrt(2))
    assert p_value == pytest.approx(0.0194193243)
    assert not passed
    assert critical is df is None
    assert result.final.err.item() == pytest.approx(np.sqrt(102) / 2)


def test_azimuth_weights_use_series_across_sessions():
    drops = reviewed_drops(
        [
            ("north_1", "n", 1, 0, 1),
            ("north_1", "n", 2, 6, 1),
            ("south", "s", 1, 2, 1),
            ("north_2", "n", 1, 12, 2),
        ]
    )
    means = processing.aggregate_drops(drops, corrections=["c_tide"])
    assert means.c_tide.tolist() == [0.5, 3.5, 6.5, 9.5]
    assert means.time.iloc[0] == pd.Timestamp("2025-01-01 00:00:30")
    original = means.copy()
    result = processing.process_occupation(means)
    pd.testing.assert_frame_equal(means, original)

    # The first north session has error 3. Reweighting the two session
    # means would lose the original series weights of 4:4:1.
    first = result.seances.loc[("n", "north_1")]
    assert (first.g_result, first.err, first["set"]) == (3, 3, 2)
    north = result.azimuths.set_index("azimuth").loc["n"]
    assert north.g_result == 4
    assert north.err == pytest.approx(np.sqrt(8))
    assert result.directions.azimuth.tolist() == ["ns"]
    assert result.t_test is None
    final = result.final.iloc[0]
    assert final.g_result == 3
    assert final.err == pytest.approx(1.5)
    assert (final["set"], final.accepted, final.rejected) == (4, 8, 4)

    project = core.GABLProject(corrections={})
    project.data = drops
    rows = project.reprocess().drop_contributions
    assert rows.id.isna().all()
    expected = np.repeat([1 / 9, 1 / 9, 1 / 4, 1 / 36], 2)
    np.testing.assert_allclose(
        rows.loc[rows.accepted, "weight"], expected, rtol=0, atol=1e-16
    )
    with pytest.raises(ValueError, match="Uncorrected gravity"):
        _ = project.correction_summary


def test_drop_contributions_with_unequal_counts_and_an_incomplete_pair():
    # The north groups have corrected values [0, 2] and [4, 10, 10],
    # hence means 1 and 8 with SEMs 1 and 2. South has mean 5. East
    # alone represents its direction with mean 13. All epochs coincide.
    drops = pd.DataFrame(
        dict(
            seance=["A", "A", "B", "B", "B", "S", "S", "E", "E", "W", "W", "A"],
            azimuth=list("nnnnnsseewwn"),
            series=1,
            nn=[1, 2, 1, 2, 3, 1, 2, 1, 2, 1, 2, 3],
            g=[1, 1, 4, 10, 10, 2, 4, 14, 16, 1, np.inf, 10000],
            err=np.arange(1, 13),
            c_tide=[1, 3, 2, 2, 2, 4, 4, 0, 0, np.nan, 1, 100],
            c_bias=-2,
            accepted=[True] * 11 + [False],
            doy=1,
            year=2025,
            xp=0,
            yp=0,
            pres=750,
            temp=20,
            h_eff=0.8,
            v0=0.45,
        ),
        index=pd.DatetimeIndex(["2025-01-01"] * 12),
    )
    project = core.GABLProject(data=drops).reprocess()

    rows = project.drop_contributions
    summary = project.correction_summary

    # North and south each get 1/4. Split north 4:1, then divide each
    # share by its own accepted count. East gets the entire other half.
    weights = [1 / 10] * 2 + [1 / 60] * 3 + [1 / 8] * 2 + [1 / 4] * 2 + [0] * 3
    assert rows.id.tolist() == list(
        zip(drops.seance, drops.series, drops.nn, strict=True)
    )
    np.testing.assert_allclose(rows.weight, weights, rtol=0, atol=1e-16)
    assert rows.loc[~rows.accepted, "id"].tolist() == [
        ("W", 1, 1),
        ("W", 1, 2),
        ("A", 1, 3),
    ]
    assert (rows.loc[~rows.accepted, ["weight", "contribution"]] == 0).all().all()
    np.testing.assert_allclose(
        rows.contribution,
        [0, 0.2, 4 / 60, 10 / 60, 10 / 60, 0.5, 0.75, 3, 3.5, 0, 0, 0],
        rtol=0,
        atol=1e-16,
    )

    # ((2.4 + 5) / 2 + 13) / 2 = 8.35 µGal. Allow a few rounding
    # units when adding the independently calculated signed terms.
    assert summary.index.tolist() == ["g", "c_tide", "c_bias"]
    np.testing.assert_allclose(summary, [8.85, 1.5, -2], rtol=0, atol=4e-15)
    np.testing.assert_allclose(
        [
            project.occupation.final.g_result.item(),
            rows.contribution.sum(),
            summary.sum(),
        ],
        8.35,
        rtol=0,
        atol=4e-15,
    )


@pytest.mark.parametrize("edit", ["accepted", "g", "c_tide", "batch", "nn"])
def test_contributions_detect_edits_to_reviewed_data(edit):
    drops = reviewed_drops([("first", " N ", 1, 1, 1), ("second", " N ", 1, 5, 2)])
    drops["g"] = drops.g_result - drops.c_tide
    drops["batch"] = [1, 1, 1, 2, 2, 2]
    project = core.GABLProject(data=drops)
    project.mean(by=["batch", "azimuth"], corrections=False)
    project._set.proc()
    np.testing.assert_allclose(
        project.drop_contributions.weight,
        [0.4, 0.4, 0, 0.1, 0.1, 0],
        rtol=0,
        atol=1e-16,
    )

    if edit == "accepted":
        project.data["accepted"] = [False, True, True] * 2
    elif edit == "nn":
        project.data["nn"] = [1, 2, 3] * 2
    else:
        project.data.loc[drops.index[0], edit] += 1

    with pytest.raises(ValueError, match="Recalculate the occupation"):
        _ = project.drop_contributions
    with pytest.raises(ValueError, match="Recalculate the occupation"):
        _ = project.correction_summary


@pytest.mark.parametrize("name", ["weight", "contribution"])
def test_contributions_cannot_replace_active_correction_columns(name):
    drops = reviewed_drops([("first", "n", 1, 0, 1)])
    project = core.GABLProject(data=drops.assign(g=drops.g_result), corrections={})
    project.set_correction(name, -1.0)
    project.reprocess()

    with pytest.raises(ValueError, match=name):
        _ = project.drop_contributions


def test_correction_summary_checks_supplied_gravity_terms():
    drops = reviewed_drops([("first", "n", 1, 0, 1)])
    project = core.GABLProject(data=drops.assign(g=drops.g_result), corrections={})
    project.reprocess()
    assert project.correction_summary.to_dict() == {"g": 0.0}

    project.data["g_result"] += 1
    project.reprocess()

    with pytest.raises(ValueError, match="do not sum"):
        _ = project.correction_summary


def test_azimuth_only_grouping_preserves_legacy_welch_decision():
    project = core.GABLProject(corrections={"c_tide": None})
    project.data = reviewed_drops(
        [
            ("n", "n", 1, 4, 1),
            ("s", "s", 1, 2, 1),
            ("w", "w", 1, 1, 1),
            ("e", "e", 1, -1, 1),
        ]
    )
    assert project.mean(by=["azimuth"], corrections=False) is project
    occupation = project._set
    assert "c_tide" not in occupation._data
    assert occupation.proc() is None
    assert occupation._seances is None

    # SciPy's p-value uses six degrees of freedom here. The report uses
    # two, so the decision depends on p even though t is below critical.
    statistic, p_value, critical, df, passed = occupation._t_test
    assert statistic == pytest.approx(3)
    assert p_value == pytest.approx(0.0240081968)
    assert df == pytest.approx(2)
    assert critical == pytest.approx(4.30265273)
    assert not passed
    assert occupation._final.err.iloc[0] == pytest.approx(np.sqrt(10) / 2)


def test_original_helper_imports():
    assert core.mean_time is processing.mean_time
    assert core.group_wmean is processing.group_wmean
    assert core.t_statistics is processing.t_statistics
