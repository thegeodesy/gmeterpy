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
