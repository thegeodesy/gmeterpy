"""Source integrity, time scales and boundaries for the shared IERS B data."""

from hashlib import sha256
from pathlib import Path

import astropy_iers_data as iers
import numpy as np
import pytest
from thegeodesy.referencing import Epoch, Interval

from gmeterpy.models._iers import installed_orientation


def test_final_midnights_and_offsets():
    table = installed_orientation(
        Epoch.from_iso("2020-06-01", scale="utc"), "final", component="ut1"
    )
    midnight = table.mjd == 57754
    pair = (table.mjd == 57753) | midnight

    assert table is installed_orientation(
        Epoch.from_iso("2020-06-01", scale="utc"), "final", component="ut1"
    )
    assert (
        table.final.source_sha256
        == sha256(Path(iers.IERS_B_FILE).read_bytes()).hexdigest()
    )
    np.testing.assert_array_equal(table.days[midnight], np.datetime64("2017-01-01"))
    np.testing.assert_array_equal(table.tai_utc[pair], [36, 37])
    np.testing.assert_allclose(table.tt_utc[pair], [68.184, 69.184])

    # TAI minus UT1 stays continuous across the 2016 leap second.
    assert abs(np.diff((table.tai_utc - table.ut1_utc)[pair]).item()) < 0.005
    for values in (
        table.days,
        table.mjd,
        table.x,
        table.y,
        table.ut1_utc,
        table.tai_utc,
    ):
        assert not values.flags.writeable


def test_coverage_includes_bracketing_midnights():
    table = installed_orientation(
        Epoch.from_iso("2020-06-01", scale="utc"), "final", component="ut1"
    )
    first = Epoch.from_datetime64(table.days[0], scale="utc")
    last = Epoch.from_datetime64(table.days[-1], scale="utc")

    table.check_coverage(first)
    table.check_coverage(last + Interval(-1))

    with pytest.raises(ValueError, match="IERS B"):
        table.check_coverage(first, previous_day=True)
    with pytest.raises(ValueError, match="IERS B"):
        table.check_coverage(last)


@pytest.mark.parametrize(
    ("start", "stop", "replacement", "message"),
    [
        (16, 26, "  57754.00", "disagree"),
        (16, 26, "  57752.00", "disagree"),
        (16, 26, "  57753.50", "disagree"),
        (26, 38, "         NaN", "fixed-width"),
        (38, 50, "         inf", "fixed-width"),
        (50, 62, "            ", "fixed-width"),
    ],
)
def test_incomplete_file(tmp_path, monkeypatch, start, stop, replacement, message):
    source = tmp_path / "iers-b"
    rows = [
        line
        for line in Path(iers.IERS_B_FILE).read_text(encoding="ascii").splitlines()
        if line[16:26].strip() in {"57752.00", "57753.00", "57754.00"}
    ]
    rows[1] = rows[1][:start] + replacement + rows[1][stop:]
    source.write_text("\n".join(rows), encoding="ascii")
    monkeypatch.setattr(iers, "IERS_B_FILE", str(source))

    with pytest.raises(ValueError, match=message):
        installed_orientation(
            Epoch.from_mjd(57753, scale="utc"), "final", component="ut1"
        )


def test_reload_after_data_update(tmp_path, monkeypatch):
    source = tmp_path / "iers-b"
    rows = Path(iers.IERS_B_FILE).read_bytes().splitlines(keepends=True)
    source.write_bytes(b"".join(rows[:6] + rows[-4:-1]))
    monkeypatch.setattr(iers, "IERS_B_FILE", str(source))

    epoch = Epoch.from_mjd(float(rows[-3][16:26]), scale="utc")
    old = installed_orientation(epoch, "final", component="ut1")
    with source.open("ab") as stream:
        stream.write(rows[-1])
    new = installed_orientation(epoch, "final", component="ut1")

    assert old.final.source_sha256 != new.final.source_sha256
    assert new.days[-1] == old.days[-1] + np.timedelta64(1, "D")
    np.testing.assert_array_equal(new.x[:-1], old.x)
