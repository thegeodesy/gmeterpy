"""KSM03 gravity predictions with station-dependent DDW99 wave groups."""

import warnings
from functools import cache
from hashlib import file_digest
from itertools import pairwise
from pathlib import Path
from struct import unpack
from threading import Lock

import erfa
import numpy as np
import pandas as pd
import pygtide
from astropy.utils import iers
from pygtide import etpred

from ._response import gravimetric_factor, station_response

# ETERNA shares mutable Fortran modules across instances. Keep initialization,
# selection of dominant waves and the final synthesis in one critical section.
_LOCK = Lock()

# Band edges in cycles per mean solar day. Exclude the permanent lines and
# separate the K1 satellites and the free core nutation resonance.
_EDGES = (
    1e-8,
    0.001,
    0.004,
    0.02,
    0.045,
    0.08,
    0.125,
    0.5,
    0.88,
    0.91,
    0.949,
    0.985,
    0.9988,
    1.001,
    1.00266,
    1.00281,
    1.0035,
    1.00525,
    1.00555,
    1.0069,
    1.012,
    1.055,
    1.5,
    2.5,
    3.5,
    4.5,
    10.0,
)


def _digest(path):
    with open(path, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@cache
def _final_table():
    # Use the installed file directly, independently of the caller's IERS table.
    return iers.IERS_B.read(iers.IERS_B_FILE), _digest(iers.IERS_B_FILE)


def _ut1_range(path):
    """Read the first and last UTC midnights in the ETERNA UT1 file."""
    # ETERNA's ETPOLC reads the binary file, even with pole and LOD effects
    # disabled. Beyond the last record it silently holds UT1-UTC constant.
    # Each 32-byte record after the header represents one UTC midnight.
    with path.open("rb") as stream:
        first_mjd, records = unpack("=ii", stream.read(8))

    if records < 3 or path.stat().st_size != records * 32:
        raise ValueError("Unexpected PyGTide UT1 table")

    first = np.datetime64("1858-11-17") + np.timedelta64(first_mjd, "D")
    return first, first + np.timedelta64(records - 2, "D")


def _check_offsets(path, days):
    """Check TT minus UTC against ERFA at every midnight on the grid.

    Since 1972 the difference is constant between leap seconds. The date
    of the last leap second alone cannot establish whether a table is stale.
    """
    records = [
        line.split()[1:]
        for line in path.read_text().splitlines()
        if line[:4].isdigit() and line[4:5] == "." and int(line[:4]) >= 1972
    ]
    transitions, offsets = np.array(records, dtype=float).T
    if not (np.diff(transitions) > 0).all():
        raise ValueError("Unordered PyGTide time offsets")

    jd = days.astype(int) + 2440587.5  # Julian date at the Unix epoch
    index = np.searchsorted(transitions, jd, side="right") - 1

    dates = pd.DatetimeIndex(days)
    expected = 32.184 + erfa.dat(dates.year, dates.month, dates.day, 0.0)

    if np.any(index < 0) or not np.allclose(
        offsets[index], expected, atol=1e-8, rtol=0
    ):
        raise ValueError("PyGTide and ERFA disagree on TT minus UTC")


def _wave_groups(latitude):
    """Select the dominant wave and expected catalogue lines for each band.

    Read the Fortran arrays after initializing the station and interval.
    The returned intervals use ETERNA's one-based, inclusive indices so the
    second prediction can be checked against the intended partition.
    """
    waves = etpred.tidwave
    count = int(waves.nw)
    frequency = waves.dthfr[:count] * 12 / np.pi

    # Only the first three lines may have zero frequency.
    if (
        count != 28474
        or not (frequency[:3] == 0).all()
        or not (np.diff(frequency) >= 0).all()
        or frequency[3] <= _EDGES[0]
        or frequency[-1] >= _EDGES[-1]
    ):
        raise RuntimeError("Unexpected PyGTide KSM03 catalogue")

    # Undo the default normalization. ETERNA scales each band relative to
    # its strongest constituent, keeping internal ratios for the other lines.
    amplitude = (
        np.hypot(waves.dx0[:count], waves.dy0[:count])
        * etpred.controlmod.dbod[0]
        / waves.dbody[:count]
    )
    if not np.isfinite(amplitude[3:]).all():
        raise RuntimeError("Invalid PyGTide wave amplitudes")

    groups = []
    intervals = []

    for low, high in pairwise(_EDGES):
        first, stop = np.searchsorted(frequency, [low, high])
        if first == stop:
            raise RuntimeError("Empty PyGTide wave group")

        lead = first + np.argmax(amplitude[first:stop])
        degree, order = map(int, waves.iaarg[lead, [11, 0]])
        factor = gravimetric_factor(degree, order, frequency[lead], latitude)
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("Invalid gravimetric factor for the selected wave")

        # Fortran includes both ends. Verify the executed intervals afterwards.
        groups.append([low, high - 1e-8, float(factor), 0.0])
        intervals.append((first + 1, stop))

    return groups, intervals


def _periodic(station, latitude, start, hours, step):
    """Synthesize the periodic correction in µGal on one regular UTC grid."""

    def run(groups=None):
        engine = pygtide.pygtide(msg=False)
        if groups is not None:
            engine.set_wavegroup(np.asarray(groups))

        engine.predict(
            *station,
            start.strftime("%Y-%m-%d"),
            hours,
            step,
            tidalpoten=8,
            tidalcompo=0,
            poltidecor=0,
            lodtidecor=0,
        )
        return engine

    # Initialize for the actual interval. A shorter run can change which
    # constituent dominates a band.
    run()
    groups, intervals = _wave_groups(latitude)
    result = run(groups).results()

    control = etpred.controlmod
    executed = np.column_stack((control.na[: control.ngr], control.ne[: control.ngr]))
    if not np.array_equal(executed, intervals):
        raise RuntimeError("Incomplete or overlapping PyGTide wave groups")

    grid = pd.date_range(start, periods=hours * 3600 // step + 1, freq=f"{step}s")
    if len(result) != len(grid) or not (result.UTC == grid).all():
        raise RuntimeError("Unexpected PyGTide time grid")

    # Convert the downward effect in nm/s² to an additive correction in µGal.
    return -result["Signal [nm/s**2]"].to_numpy() / 10, groups


def _blocks(days):
    """Bound grid size and skip gaps between occupations."""
    breaks = np.flatnonzero(np.diff(days) > np.timedelta64(1, "D")) + 1

    for run in np.split(days, breaks):
        for offset in range(0, len(run), 366):
            yield run[offset : offset + 366]


def _synthesize(epochs, station, latitude):
    """Interpolate each block into the original observation order."""
    dates = epochs.astype("datetime64[D]")
    days = np.unique(dates)

    data = Path(pygtide.__file__).parent / "commdat"
    first, last = _ut1_range(data / "etpolut1.bin")

    # Each grid starts at midnight and may include the following midnight.
    # Interpolation also needs a record preceding the first day.
    if days[0] <= first or days[-1] >= last:
        raise ValueError(
            f"PyGTide UT1 coverage requires dates after {first} and before {last}"
        )

    periodic = np.empty(len(epochs))
    blocks = []

    for block in _blocks(days):
        take = (dates >= block[0]) & (dates <= block[-1])
        start = pd.Timestamp(block[0], tz="UTC")
        seconds = (epochs[take] - block[0]) / np.timedelta64(1, "s")

        if (seconds % 3600 == 0).all():
            step = 3600
            hours = max(1, int(seconds.max() // 3600))
            grid_days = block
        else:
            step = 60
            hours = 24 * len(block)
            # Include the following midnight used for the last interpolation.
            grid_days = np.append(block, block[-1] + np.timedelta64(1, "D"))

        _check_offsets(data / "etddt.dat", grid_days)

        # The offsets have been checked for every date, including the endpoint.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Please consider updating the leap second database 'etddt.dat'",
                category=UserWarning,
                module="pygtide.core",
            )
            values, groups = _periodic(station, latitude, start, hours, step)

        periodic[take] = np.interp(
            seconds, np.arange(len(values)) * step, values, left=np.nan, right=np.nan
        )
        blocks.append(
            dict(start_utc=start.isoformat(), hours=hours, step_s=step, groups=groups)
        )

    inputs = {
        name: _digest(data / name)
        for name in ("ksm03.bin", "etddt.dat", "etpolut1.bin")
    }

    return periodic, blocks, inputs


def predict(time, latitude_deg, longitude_deg, height_m):
    """Run PyGTide for one station and return the correction and its provenance.

    This is the numerical backend for
    `gmeterpy.models.tides.solid_earth_tide`. The public function validates
    the station, converts its coordinates to degrees and metres, and
    supplies a one-dimensional copy of the observation times.

    Parameters
    ----------
    time : astropy.time.Time
        Nonempty vector of UTC epochs. The order of the observations is
        independent of the chronological order of the prediction blocks.
    latitude_deg : float
        WGS84 geodetic latitude in degrees north, from -90 to 90.
    longitude_deg : float
        WGS84 longitude in degrees east, from -180 to 180.
    height_m : float
        Height above the WGS84 ellipsoid in metres, from -500 to 5000.

    Returns
    -------
    correction : numpy.ndarray
        One additive correction in µGal per input epoch. Each value is
        the sum of the periodic contribution and the direct permanent
        correction evaluated at the corresponding Terrestrial Time.
    metadata : dict
        Station coordinates, PyGTide version, physical conventions and
        SHA-256 checksums of the catalogue and time files. The ``blocks``
        list records the UTC grid and the 26 wave groups used in each run.

    Raises
    ------
    ValueError
        If a time falls outside the supported interval or during a leap
        second, time data are inconsistent, or the selected wave cannot
        supply a stable positive gravimetric factor.
    RuntimeError
        If the catalogue layout, executed wave groups or returned UTC grid
        differ from those expected for the configured engine.

    Notes
    -----
    The final IERS B table determines which observation epochs are accepted.
    ETERNA reads UT1 minus UTC from PyGTide's own binary table. The file
    digests distinguish the two sources. The TT minus UTC offsets used by
    PyGTide must agree with ERFA on every grid date.

    Calls through this backend are serialized because ETERNA shares state
    across engine instances. Astropy's automatic IERS downloads are disabled
    for the duration of the calculation and the previous setting is restored
    on exit. The lock cannot protect direct calls to PyGTide made elsewhere.

    Examples
    --------
    Inspect the sampling interval and number of wave groups selected for
    an observation between minute marks.

    >>> from astropy.time import Time
    >>> from gmeterpy.models.tides._pygtide import predict
    >>> epochs = Time(["2020-06-01T17:23:15.250"], scale="utc")
    >>> values, metadata = predict(epochs, 45.0, 12.0, 100.0)
    >>> values.round(3).tolist()
    [-24.82]
    >>> block = metadata["blocks"][0]
    >>> block["step_s"], len(block["groups"])
    (60, 26)
    """
    station = (latitude_deg, longitude_deg, height_m)

    with _LOCK, iers.conf.set_temp("auto_download", False):
        table, checksum = _final_table()
        _, status = time.get_delta_ut1_utc(iers_table=table, return_status=True)

        if not np.all(status == iers.FROM_IERS_B):
            raise ValueError("Epoch outside final IERS B coverage")
        if (time.mjd < 41317).any():
            raise ValueError("The correction requires UTC dates from 1972 onwards")
        if (time.ymdhms.second >= 60).any():
            raise ValueError("PyGTide cannot represent a UTC leap second")

        latitude, permanent = station_response(latitude_deg, height_m, time.tt)
        periodic, blocks, inputs = _synthesize(time.datetime64, station, latitude)

    inputs["iers_b"] = checksum

    return periodic + permanent, {
        "model": "pygtide",
        "version": pygtide.__version__,
        "potential": "KSM03",
        "response": "DDW99",
        "tide_system": "zero-tide",
        "permanent": "direct once",
        "pole": False,
        "lod": False,
        "latitude_deg": latitude_deg,
        "longitude_deg": longitude_deg,
        "ellipsoidal_height_m": height_m,
        "inputs_sha256": inputs,
        "blocks": blocks,
    }
