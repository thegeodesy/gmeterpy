"""Daily Earth orientation from the installed IERS B and IERS A files."""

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


@dataclass(frozen=True)
class _Extension:
    """Indices of the last final and rapid midnights in an extended grid."""

    sha256: str
    last_final: int
    last_rapid: int


@dataclass(frozen=True, eq=False)
class EarthOrientation:
    """Daily Earth orientation and time offsets on a common UTC grid.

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
    extension: _Extension | None = None

    @property
    def tt_utc(self):
        """Return TT minus UTC in seconds at each midnight."""
        return self.tai_utc + 32.184

    @property
    def inputs_sha256(self):
        """Identify the exact files contributing rows to this grid."""
        inputs = {"iers_b": self.source_sha256}
        if self.extension is not None:
            inputs["iers_a"] = self.extension.sha256
        return inputs

    def status(self, time):
        """Classify each UTC interval by the less certain of its endpoints."""
        if self.extension is None:
            return np.full(time.shape, "final")

        final = Time(self.mjd[self.extension.last_final], format="mjd", scale="utc")
        rapid = Time(self.mjd[self.extension.last_rapid], format="mjd", scale="utc")
        return np.where(
            time < final, "final", np.where(time < rapid, "rapid", "predicted")
        )

    @property
    def metadata(self):
        """Return the source, release and midnight bounds for result metadata."""
        metadata = {
            "source": "IERS B",
            "status": "final",
            "data_version": self.data_version,
            "first_midnight_utc": str(self.days[0]),
            "last_midnight_utc": str(self.days[-1]),
        }
        if self.extension is not None:
            has_predictions = self.extension.last_rapid < len(self.days) - 1
            metadata.update(
                source="IERS B + IERS A",
                status="predicted" if has_predictions else "rapid",
                final_last_midnight_utc=str(self.days[self.extension.last_final]),
                rapid_last_midnight_utc=str(self.days[self.extension.last_rapid]),
            )
        return metadata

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
            source = self.metadata
            raise ValueError(
                f"Epoch outside {source['status']} {source['source']} coverage "
                f"[{self.days[start]}, {self.days[-1]}) UTC"
            )


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _column(table, name, unit, source="IERS B"):
    column = table[name]
    if np.any(getattr(column, "mask", False)):
        raise ValueError(f"Missing {source} values in {name}")

    values = np.array(column.to_value(unit), dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite {source} values in {name}")

    values.flags.writeable = False
    return values


def _midnights(mjd):
    days = np.datetime64("1858-11-17") + mjd.astype("timedelta64[D]")
    dates = pd.DatetimeIndex(days)
    tai_utc = np.asarray(erfa.dat(dates.year, dates.month, dates.day, 0.0))
    days.flags.writeable = False
    tai_utc.flags.writeable = False
    return days, tai_utc


@lru_cache(maxsize=1)
def _read_final(path, checksum, data_version):
    table = iers.IERS_B.read(str(path))
    if _digest(path) != checksum:
        raise RuntimeError("IERS B changed while being read")

    mjd = _column(table, "MJD", u.day)
    if len(mjd) < 3 or (mjd % 1).any() or not (np.diff(mjd) == 1).all():
        raise ValueError("Expected consecutive UTC midnights in IERS B")

    days, tai_utc = _midnights(mjd)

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


@lru_cache(maxsize=1)
def _read_a(path, checksum, last_final):
    table = iers.IERS_A.read(str(path))
    if _digest(path) != checksum:
        raise RuntimeError("IERS A changed while being read")

    # The B columns embedded in finals2000A can lag the installed C04 file.
    # Keep every C04 row, including the left endpoint of the first new day.
    mjd = _column(table, "MJD", u.day, "IERS A")
    later = mjd > last_final
    if not np.array_equal(mjd[later], last_final + np.arange(1, later.sum() + 1)):
        raise ValueError("Expected consecutive UTC midnights from IERS B into IERS A")

    return table[later]


def _rapid_count(table, flag):
    flags = table[flag]
    if np.any(getattr(flags, "mask", False)) or not np.isin(flags, ["I", "P"]).all():
        raise ValueError(f"Missing or unknown IERS A flag in {flag}")

    count = int(np.count_nonzero(flags == "I"))
    if not (flags[:count] == "I").all():
        raise ValueError(f"Rapid IERS A values follow predictions in {flag}")
    return count


@lru_cache(maxsize=4)
def _extend(final, path, checksum, rapid_count, stop):
    tail = _read_a(path, checksum, final.mjd[-1])[:stop]

    def append(values, name, unit):
        combined = np.concatenate((values, _column(tail, name, unit, "IERS A")))
        combined.flags.writeable = False
        return combined

    mjd = append(final.mjd, "MJD", u.day)
    days, tai_utc = _midnights(mjd)
    last_final = len(final.mjd) - 1

    return EarthOrientation(
        mjd=mjd,
        days=days,
        x=append(final.x, "PM_x_A", u.arcsec),
        y=append(final.y, "PM_y_A", u.arcsec),
        ut1_utc=append(final.ut1_utc, "UT1_UTC_A", u.s),
        tai_utc=tai_utc,
        source_sha256=final.source_sha256,
        data_version=final.data_version,
        extension=_Extension(checksum, last_final, last_final + rapid_count),
    )


def select_earth_orientation(time, policy, *, component, previous_day=False):
    """Select the most precise offline series that covers every UTC interval.

    Parameters
    ----------
    time : astropy.time.Time
        Nonempty UTC observations, scalar or array.
    policy : {'final', 'rapid', 'predicted'}
        Least certain source permitted. Final IERS B takes precedence at
        every midnight. Rapid estimates and predictions extend it in order.
    component : {'ut1', 'pole'}
        Use the Bulletin A quality flag for UT1 minus UTC or for polar
        motion. The two quantities may enter prediction on different days.
    previous_day : bool, optional
        Require the preceding midnight as well for ETERNA. Direct
        interpolation needs only the two bracketing rows by default.

    Returns
    -------
    EarthOrientation
        Cached read-only grid covering both midnights of each observation
        day, plus the previous midnight if requested.

    Raises
    ------
    ValueError
        If the policy is unknown, the series is incomplete or an interval
        requires a source outside the requested policy.
    RuntimeError
        If an input file changes while being read.
    """
    if not isinstance(policy, str) or policy not in ("final", "rapid", "predicted"):
        raise ValueError("earth_orientation must be 'final', 'rapid' or 'predicted'")
    if component not in ("ut1", "pole"):
        raise ValueError("Expected UT1 or pole coordinates")

    table = final_earth_orientation()
    last = Time(table.mjd[-1], format="mjd", scale="utc")
    if policy != "final" and np.any(time >= last):
        path = Path(iers.IERS_A_FILE)
        checksum = _digest(path)
        tail = _read_a(path, checksum, table.mjd[-1])
        flag = "UT1Flag_A" if component == "ut1" else "PolPMFlag_A"
        rapid_count = _rapid_count(tail, flag)

        stop = rapid_count
        rapid_end = Time(table.mjd[-1] + rapid_count, format="mjd", scale="utc")
        if policy == "predicted" and np.any(time >= rapid_end):
            stop = len(tail)

        if stop:
            table = _extend(table, path, checksum, rapid_count, stop)

    table.check_coverage(time, previous_day=previous_day)
    return table
