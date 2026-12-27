"""Coverage for directed table inputs to the historical adjustment."""

import pandas as pd
import pytest

from gmeterpy.analysis import tie_closures
from gmeterpy.survey import GravityValues, Ties


def test_table_direction_and_round_trip(tmp_path):
    rows = pd.DataFrame(
        {
            "from": ["B", "A", "B"],
            "to": ["A", "C", "C"],
            "delta_g": [-2.0, 4.5, 3.0],
            "stdev": 0.01,
            "meter_sn": "M",
            "date": "2026-01-01",
            "operator": "team",
        }
    )
    original = rows.copy()
    assert Ties.load_from_path(tmp_path).data.empty

    pairs = Ties(rows)
    with pd.option_context("display.float_format", None):
        pairs.to_file(tmp_path / "ties-1.txt")
        folder = tmp_path / "nested"
        folder.mkdir()
        pairs.to_file(folder / "ties-2.txt")
        assert pd.options.display.float_format is None

    pd.testing.assert_frame_equal(rows, original)
    assert "2.0000" in (tmp_path / "ties-1.txt").read_text()
    restored = Ties.load_from_path(tmp_path)
    assert restored.data.delta_g.tolist() == [2, 2, 4.5, 4.5, 3, 3]
    assert restored.stations().tolist() == ["A", "B", "C"]

    ((cycle, misclosure),) = tie_closures(restored, root="A")
    assert set(cycle) == {"A", "B", "C"}
    assert abs(misclosure) == pytest.approx(0.5)
    assert tie_closures(restored, by="meter_sn", root="A") == {
        "M": [(cycle, misclosure)]
    }


def test_station_file_format_is_local(tmp_path):
    path = tmp_path / "stations.txt"
    station = GravityValues(pd.DataFrame({"name": ["A"], "g": [123.45678]}))

    with pd.option_context("display.float_format", None):
        station.to_file(path, index=False)
        assert pd.options.display.float_format is None

    assert "123.4568" in path.read_text()
    reloaded = GravityValues.from_file(path, sep=r"\s+")
    assert reloaded.stations().tolist() == ["A"]
    assert reloaded.data.g.iloc[0] == pytest.approx(123.4568)
