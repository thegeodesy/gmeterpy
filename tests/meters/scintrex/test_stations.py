"""Exercise independent evidence for gravity groups, time gaps and installations."""

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from numpy.testing import assert_allclose

from gmeterpy.core import RelativeReadings
from gmeterpy.survey import RelativeObservations


def survey(read, rows):
    return read(rows, use_drift=False).native.observations(
        loop="day", utc_offset=0 * u.h
    )


def test_move_without_a_pause_or_code_change(export_file):
    rows = [
        ("07", i / 60, 100 + (i % 10 - 4.5) * 0.00012 + (i // 10) * 0.01)
        for i in range(20)
    ]
    loop = survey(export_file, rows)

    proposed = loop.cluster(2, seed=7)
    times = loop.sequences(5 * u.min)

    assert times.sequence.tolist() == [1] * 20
    assert proposed.group.tolist() == [1] * 10 + [2] * 10
    assert proposed.sid.tolist() == ["07"] * 20
    assert proposed.attrs == dict(k=2, seed=7, channel="g_result")
    assert_allclose(
        proposed.centre_mgal, np.repeat([102.0, 102.01], 10), rtol=0, atol=1e-12
    )
    assert_allclose(
        proposed.distance_mgal,
        abs(proposed.g_result - proposed.centre_mgal),
        atol=1e-13,
    )
    pd.testing.assert_frame_equal(
        loop.take(reversed(loop.ids)).cluster(2, seed=7), proposed
    )
    assert "point" not in loop.table

    names = {row.id: "A" if row.group == 1 else "B" for row in proposed.itertuples()}
    checked = loop.assign(names, reason="Field notes record a move at sample 11")
    assert checked.table.sid.tolist() == ["07"] * 20
    assert checked.summary().point.tolist() == ["A", "B"]


def test_clock_and_missing_data_flags_do_not_assign_points(export_file):
    loop = survey(export_file, [("A", i, 1) for i in (0, 1, 3, 3, 2, 4)])
    report = loop.sequences(60 * u.min)
    assert report.sequence.tolist() == [1, 1, 2, 2, 2, 3]
    assert report.clock_warning.tolist() == [False, False, False, True, True, False]
    pieces = loop.take(loop.ids[::2])
    assert pieces.sequences(1 * u.day).missing_rows.tolist() == [False, True, True]
    with pytest.raises(ValueError, match="complete"):
        pieces.assign(reason="bad")
    for ids in (loop.ids[1:], loop.ids[:-1]):
        with pytest.raises(ValueError, match="complete"):
            loop.take(ids).assign(reason="partial")
    assert loop.cluster(1).group.tolist() == [1] * 6
    with pytest.raises(ValueError, match="distinct"):
        loop.cluster(2)
    with pytest.raises(ValueError, match="gap"):
        loop.sequences(0 * u.h)
    with pytest.raises(ValueError, match="gap"):
        loop.sequences(1)


def test_confirmed_setups_survive_review_and_splits(export_file):
    loop = survey(
        export_file, [("A", 0, 1), ("A", 1, 1), ("A", 2, 100), ("B", 3, 2), ("A", 4, 1)]
    )
    ids = loop.ids
    trial = loop.reject(ids[2], reason="Knock").take(reversed(ids))
    proposed = trial.cluster(2, channel="g_vendor")
    assert proposed.group.tolist() == [1, 1, 2, 2, 1]
    assert proposed.centre_mgal.tolist() == [3, 3, 4, 4, 3]

    layout = trial.assign(starts=[ids[2]], reason="Changed tripod")
    summary = layout.summary()
    assert layout.table.setup.tolist() == [4, 3, 2, 1, 1]
    assert layout.table["sample"].tolist() == [1, 1, 1, 2, 1]
    assert summary.recorded.tolist() == [2, 1, 1, 1]
    assert summary.accepted.tolist() == [2, 0, 1, 1]
    assert np.isnan(summary.mean_mgal.iloc[1])
    assert summary.scatter_mgal.isna().tolist() == [False, True, True, True]
    assert layout.assignments[0].reason == "Changed tripod"

    restored = RelativeObservations.combine(
        [layout.take(ids[1:]), layout.take(ids[:1])]
    )
    assert restored.table["sample"].tolist() == [1, 2, 1, 1, 1]
    alternative = restored.assign({ids[2]: "B"}, reason="Corrected notes")
    assert alternative.assignments[:-1] == layout.assignments
    assert alternative.table.setup.tolist() == [1, 1, 2, 2, 3]
    assert alternative.accepted == restored.accepted
    with pytest.raises(ValueError, match="assignment"):
        RelativeObservations.combine([layout.take(ids[1:]), alternative.take(ids[:1])])


def test_invalid_review(export_file):
    loop = survey(export_file, [("A", 1, 1)])
    with pytest.raises(ValueError, match="Assign"):
        loop.summary()
    with pytest.raises(ValueError, match="point"):
        loop.assign({loop.ids[0]: " "}, reason="review")
    with pytest.raises(KeyError):
        loop.assign(starts=["missing"], reason="review")
    with pytest.raises(ValueError, match="seed"):
        loop.cluster(1, seed=-1)
    with pytest.raises(ValueError, match="g_result"):
        loop.cluster(1, channel="sid")


def test_legacy_auto_sid_preserves_first_codes():
    data = pd.DataFrame(
        {"sid": [7] * 4, "g": [1.0, 1.0, 2.0, 2.0]},
        index=pd.date_range("2017", periods=4, freq="min"),
    )
    readings = RelativeReadings(data, auto_sid=True, number_of_stations=2)
    assert readings.data.sid.tolist() == [0, 0, 1, 1]
    assert readings.data.setup.tolist() == [1, 1, 2, 2]
    assert readings.auto_sid(2).data.sid_original.tolist() == [7] * 4
    assert data.sid.tolist() == [7] * 4


def test_legacy_output_still_uses_only_the_active_code(export_file, tmp_path):
    reader = export_file([("A", 0, 1), ("B", 1, 2), ("A", 2, 1)])
    target = tmp_path / "readings.txt"
    reader.to_file(target)
    before = target.read_text().splitlines()[0].split()
    reader.auto_sid(2)
    reader.to_file(target)
    assert target.read_text().splitlines()[0].split() == before
    assert reader.data.sid_original.tolist() == ["A", "B", "A"]
