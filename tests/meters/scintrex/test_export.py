"""Preserve the file as distinct evidence alongside the working reduction."""

import pandas as pd
import pytest
from astropy import units as u
from numpy.testing import assert_allclose

from gmeterpy.meters.scintrex import ScintrexCG5, ScintrexExport


@pytest.mark.parametrize("tide", [False, True])
@pytest.mark.parametrize("drift", [False, True])
def test_native_indications(export_file, tide, drift):
    reader = export_file(
        [("001", 24, 90), ("002", 24, 91)],
        rate=0.5,
        offset=-1,
        use_tide=tide,
        use_drift=drift,
    )

    native = reader.native
    assert isinstance(native, ScintrexExport)
    data = native.table
    assert native.instrument == reader.instrument_name
    assert native.active_corrections == tuple(reader.corrections)
    assert data.sid.tolist() == ["001", "002"]
    assert data.meter_sn.tolist() == ["007"] * 2
    assert data.source_line.tolist() == [len(native.lines) - 1, len(native.lines)]
    assert (
        native.lines[data.source_line.iloc[0] - 1].split()[3]
        == f"{data.g_vendor.iloc[0]:.10f}"
    )
    assert data.time.tolist() == ["00:00:00"] * 2
    assert data.date.tolist() == ["2020-01-02"] * 2
    assert data.epoch.tolist() == reader.index.tolist()
    assert data.g.tolist() == [90, 91]
    assert data.g_result.tolist() == reader.data.g_result.tolist()
    assert data.g_result.iloc[0] == 90 + 2 * tide - 0.5 * drift
    assert data.header_drift.tolist() == [-0.5, -0.5]
    assert data.c_tide.tolist() == [2, 2]
    assert native.quantity("dur").to_value(u.min).tolist() == [1, 1]
    assert_allclose(
        native.quantity("stdev").to_value(u.uGal),
        1 if isinstance(reader, ScintrexCG5) else 8,
    )
    with pytest.raises(KeyError):
        native.quantity("sid")

    if isinstance(reader, ScintrexCG5):
        assert data.tide_applied.all()
        assert data.dectime.tolist() == [0.5, 0.5]
        assert data.terr.tolist() == [0.1, 0.1]
        assert data.epoch.iloc[0] == pd.Timestamp("2020-01-01 23:00")
        assert data.g_vendor.tolist() == [91.5, 92.5]
        assert "g_raw" not in data
    else:
        assert data.vendor_flags.tolist() == ["01011"] * 2
        assert data.drift_vendor.tolist() == [-8, -8]
        assert data.g_raw.tolist() == [90, 91]
        assert data.g_vendor.tolist() == [92, 93]
        assert data.epoch.iloc[0] == pd.Timestamp("2020-01-02 00:00")
        assert data.lat_gps.isna().all()
        assert_allclose(native.quantity("stderr").to_value(u.uGal), 1)


def test_snapshot_independent_of_working_table_and_output(export_file, tmp_path):
    reader = export_file([("A", 0, 10), ("B", 1, 11), ("A", 2, 10)])
    original = reader.native.table
    target = tmp_path / "readings.txt"

    reader.to_file(target)
    text = target.read_text()
    assert "g_result" in text
    assert not {
        "source_line",
        "g_vendor",
        "g_raw",
        "vendor_flags",
        "header_drift",
    }.intersection(text.split())

    detached = reader.native.table
    detached.loc[0, "sid"] = "wrong"
    reader.native.quantity("g_vendor")[0] = 0 * u.mGal
    reader.set_correction("c_tide", 100.0)
    reader.data = reader.data.iloc[::-2]
    piece = reader.split("sid")[0]
    pd.testing.assert_frame_equal(reader.native.table, original)
    pd.testing.assert_frame_equal(piece.native.table, original)
    assert len(piece.data) == 2


def test_cg5_keeps_each_header_switch_and_original_text(tmp_path):
    path = tmp_path / "survey.txt"
    row = "1 A 20 100 .001 0 0 25 2 60 0 00:00:00 0 0 2020-01-02\n"
    path.write_text(
        "/ Drift: 0.5\n/ DriftTime Start: 00:00:00\n"
        "/ DriftDate Start: 2020-01-01\n/ Operator: AbC\n"
        f"/ Tide Correction: NO\n{row}/ Tide Correction: YES\n{row}",
        encoding="ascii",
    )

    native = ScintrexCG5(path, use_tide=False, use_drift=False).native

    assert native.lines[3] == "/ Operator: AbC"
    assert native.table.tide_applied.tolist() == [False, True]
    assert native.table.g.tolist() == [100.5, 98.5]
    assert native.table.g_vendor.tolist() == [100, 100]
