"""Source integrity, time scales and boundaries for the shared IERS B data."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time
from astropy.utils import iers
from astropy.utils.masked import Masked

from gmeterpy.models._earth_orientation import final_earth_orientation


def test_final_midnights_and_offsets():
    table = final_earth_orientation()
    midnight = table.mjd == 57754
    pair = (table.mjd == 57753) | midnight

    assert table is final_earth_orientation()
    assert (
        table.source_sha256 == sha256(Path(iers.IERS_B_FILE).read_bytes()).hexdigest()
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
    table = final_earth_orientation()
    first = Time(table.days[0])
    last = Time(table.days[-1])

    table.check_coverage(first)
    table.check_coverage(last - 1 * u.ns)

    with pytest.raises(ValueError, match="IERS B"):
        table.check_coverage(first, previous_day=True)
    with pytest.raises(ValueError, match="IERS B"):
        table.check_coverage(last)


@pytest.mark.parametrize(
    ("column", "values", "message"),
    [
        ("MJD", [57752, 57754, 57755], "consecutive"),
        ("MJD", [57752, 57752, 57753], "consecutive"),
        ("MJD", [57752.5, 57753.5, 57754.5], "midnights"),
        ("PM_x", [0.1, np.nan, 0.3], "PM_x"),
        ("PM_y", [0.1, np.inf, 0.3], "PM_y"),
        ("UT1_UTC", None, "Missing"),
    ],
)
def test_incomplete_file(tmp_path, monkeypatch, column, values, message):
    source = tmp_path / "iers-b"
    source.write_text("test")
    table = iers.IERS_B(
        {
            "MJD": [57752, 57753, 57754] * u.day,
            "PM_x": [0.1, 0.2, 0.3] * u.arcsec,
            "PM_y": [0.3, 0.2, 0.1] * u.arcsec,
            "UT1_UTC": [-0.4, -0.4, 0.6] * u.s,
        }
    )
    if values is None:
        table[column] = Masked(table[column], mask=[False, True, False])
    else:
        table[column] = values * table[column].unit

    monkeypatch.setattr(iers, "IERS_B_FILE", str(source))
    monkeypatch.setattr(iers.IERS_B, "read", lambda _: table)

    with pytest.raises(ValueError, match=message):
        final_earth_orientation()


def test_reload_after_data_update(tmp_path, monkeypatch):
    source = tmp_path / "iers-b"
    rows = Path(iers.IERS_B_FILE).read_bytes().splitlines(keepends=True)
    source.write_bytes(b"".join(rows[:6] + rows[-4:-1]))
    monkeypatch.setattr(iers, "IERS_B_FILE", str(source))

    old = final_earth_orientation()
    with source.open("ab") as stream:
        stream.write(rows[-1])
    new = final_earth_orientation()

    assert old.source_sha256 != new.source_sha256
    assert new.days[-1] == old.days[-1] + np.timedelta64(1, "D")
    np.testing.assert_array_equal(new.x[:-1], old.x)
