"""Final Earth orientation at UTC midnight from the installed IERS B file."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

import erfa
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.time import Time
from astropy.utils import iers


@dataclass(frozen=True, eq=False)
class EarthOrientation:
    """Daily final Earth orientation and time offsets on a common UTC grid.

    Each array has one value per integer MJD, starting at the first available
    midnight. Polar motion follows the IERS x and y convention in arcseconds.
    All time differences are in seconds, with the first scale minus the
    second. The last midnight is an interpolation endpoint.
    """

    mjd: np.ndarray
    days: np.ndarray
    x: np.ndarray
    y: np.ndarray
    ut1_utc: np.ndarray
    tai_utc: np.ndarray
    source_sha256: str
    data_version: str

    @property
    def tt_utc(self):
        """Return TT minus UTC in seconds at each midnight."""
        return self.tai_utc + 32.184

    @property
    def metadata(self):
        """Return the source, release and midnight bounds for result metadata."""
        return {
            "source": "IERS B",
            "status": "final",
            "data_version": self.data_version,
            "first_midnight_utc": str(self.days[0]),
            "last_midnight_utc": str(self.days[-1]),
        }

    def check_coverage(self, time, *, previous_day=False):
        """Require a complete interpolation interval for every observation.

        Parameters
        ----------
        time : astropy.time.Time
            Scalar or array of UTC observations.
        previous_day : bool, optional
            Also require a row preceding each observation day. ETERNA reads
            that row even with the pole and length-of-day corrections off.

        Raises
        ------
        ValueError
            If any epoch precedes the first usable midnight or reaches the
            final one. The last row is available for interpolation only.
        """
        # A single floating-point MJD can round the last observation up
        # to midnight. Compare Astropy's two-part times instead.
        start = int(previous_day)
        first = Time(self.mjd[start], format="mjd", scale="utc")
        last = Time(self.mjd[-1], format="mjd", scale="utc")
        if np.any(time < first) or np.any(time >= last):
            raise ValueError(
                f"Epoch outside final IERS B coverage "
                f"[{self.days[start]}, {self.days[-1]}) UTC"
            )


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _column(table, name, unit):
    column = table[name]
    if np.any(getattr(column, "mask", False)):
        raise ValueError(f"Missing IERS B values in {name}")

    values = np.array(column.to_value(unit), dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite IERS B values in {name}")

    values.flags.writeable = False
    return values


@lru_cache(maxsize=1)
def _read_final(path, checksum, data_version):
    table = iers.IERS_B.read(str(path))
    if _digest(path) != checksum:
        raise RuntimeError("IERS B changed while being read")

    mjd = _column(table, "MJD", u.day)
    if len(mjd) < 3 or (mjd % 1).any() or not (np.diff(mjd) == 1).all():
        raise ValueError("Expected consecutive UTC midnights in IERS B")

    days = np.datetime64("1858-11-17") + mjd.astype("timedelta64[D]")
    dates = pd.DatetimeIndex(days)
    tai_utc = np.asarray(erfa.dat(dates.year, dates.month, dates.day, 0.0))
    days.flags.writeable = False
    tai_utc.flags.writeable = False

    return EarthOrientation(
        mjd=mjd,
        days=days,
        x=_column(table, "PM_x", u.arcsec),
        y=_column(table, "PM_y", u.arcsec),
        ut1_utc=_column(table, "UT1_UTC", u.s),
        tai_utc=tai_utc,
        source_sha256=checksum,
        data_version=data_version,
    )


def final_earth_orientation():
    """Read the installed final IERS B data without downloading a table.

    Returns
    -------
    EarthOrientation
        Read-only arrays of equal length on a continuous UTC midnight grid.
        The source checksum identifies the exact IERS C04 file. The result
        is reused until the contents of that file change.

    Raises
    ------
    ValueError
        If daily records are missing, repeated, unordered or incomplete.
    RuntimeError
        If the file changes during parsing.

    Notes
    -----
    The source is Astropy's installed IERS B file. The caller's current
    Astropy Earth orientation table does not affect the result. ERFA supplies
    TAI minus UTC at midnight, including the offset change after a leap
    second. Interpolate UT1 minus UTC only with leap seconds accounted for.
    """
    path = Path(iers.IERS_B_FILE)
    return _read_final(path, _digest(path), version("astropy-iers-data"))
