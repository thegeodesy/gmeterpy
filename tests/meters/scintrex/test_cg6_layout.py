"""A different DAT layout can place latitude in the raw gravity column."""

import pytest

from gmeterpy.meters.scintrex import ScintrexCG6

_HEADER = "/ Drift Rate: 0.0\n/ Drift Zero Time: 2017-06-21 12:00:00\n"
_COLUMNS = (
    "/Station Date Time CorrGrav Line StdDev StdErr RawGrav X Y SensorTemp "
    "TideCorr TiltCorr TempCorr DriftCorr MeasurDur InstrHeight LatUser LonUser "
    "ElevUser LatGPS LonGPS ElevGPS Corrections[drift-temp-na-tide-tilt]"
)
_ROW = (
    "Line7 2017-06-21 14:02:09 1657.75 1 0.01 0.001 1650.25 0 0 25 "
    "1 2 3 4 60 1 38.5 -108 2000 -- -- -- 01011"
)
_STREAM = (
    "2017 6 21 14 2 9 0 38.5 -108 2000 1650.25 1657.75 0 0 "
    "57 99 99 31 0 0 0 0 0 38.5 -108 1 6 2 1999 0 -0.003 128"
)


@pytest.mark.parametrize("prefix", ["", "\ufeff"])
@pytest.mark.parametrize(
    "columns", ["", _COLUMNS[1:] + "\n", _COLUMNS.replace(" ", "\t") + "\n"]
)
def test_station_export(tmp_path, prefix, columns):
    path = tmp_path / "survey.dat"
    path.write_text(
        prefix + _HEADER + "/ Survey Name: Base Station\n" + columns + _ROW,
        encoding="utf-8",
    )

    native = ScintrexCG6(path).native
    row = native.table.iloc[0]

    assert (row.sid, row.epoch.year) == ("Line7", 2017)
    assert (row.g_raw, row.g_vendor, row.lat_user) == (1650.25, 1657.75, 38.5)
    assert native.lines[row.source_line - 1] == _ROW
    assert native.lines[0].startswith(prefix + "/")


@pytest.mark.parametrize("prefix", ["", "\ufeff"])
@pytest.mark.parametrize("metadata", [_HEADER, "", "/ Column Headers:\n/ Year\n"])
def test_reject_stream_before_interpreting_fields(tmp_path, prefix, metadata):
    path = tmp_path / "survey.dat"
    path.write_text(prefix + metadata + _STREAM, encoding="utf-8")

    with pytest.raises(ValueError, match=r"CG-6.*line [13]"):
        ScintrexCG6(path)


@pytest.mark.parametrize(
    "invalid",
    [
        _STREAM,
        " ".join(_STREAM.split()[:24]),
        _ROW.rsplit(" ", 1)[0],
        _ROW + " extra",
        _COLUMNS.replace("CorrGrav", "RawGrav").replace(
            "StdErr RawGrav", "StdErr CorrGrav"
        ),
        _COLUMNS.replace("Station Date", "Date Station"),
        _COLUMNS.replace("RawGrav ", ""),
        _COLUMNS.replace("Station", "StationID")
        .replace("RawGrav", "CorrectedGravity")
        .replace("CorrGrav", "RawGravity(mGals)"),
    ],
)
def test_validate_every_row_and_declaration(tmp_path, invalid):
    path = tmp_path / "survey.dat"
    path.write_text(_HEADER + _ROW + "\n" + invalid, encoding="utf-8")

    with pytest.raises(ValueError, match=r"CG-6.*line 4"):
        ScintrexCG6(path)


def test_decline_missing_drift_header(tmp_path):
    path = tmp_path / "survey.dat"
    path.write_text(_ROW, encoding="utf-8")

    with pytest.raises(ValueError, match=r"CG-6.*line 1.*drift"):
        ScintrexCG6(path)
