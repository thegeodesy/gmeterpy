"""KSM03 gravity predictions with station-dependent DDW99 wave groups."""

import os
from threading import Lock

import numpy as np
import pandas as pd
import pygtide
from astropy.time import Time
from astropy.utils import iers

from .._earth_orientation import select_earth_orientation
from ._response import station_response
from ._worker import TideWorker

_LOCK = Lock()
_worker = None


def _close_worker():
    global _worker
    if _worker is not None:
        worker, _worker = _worker, None
        worker.close()


def _after_fork():
    # A child must neither communicate through the parent's pipes nor
    # remove the parent's data directory when it exits.
    global _LOCK, _worker
    _LOCK = Lock()
    _worker = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _get_worker(table):
    global _worker
    if (
        _worker is None
        or _worker.table is not table
        or _worker.process.poll() is not None
    ):
        _close_worker()
        _worker = TideWorker(table)

    return _worker


def _check_offsets(path, days, table):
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

    expected = table.tt_utc[(days - table.days[0]).astype(int)]

    if np.any(index < 0) or not np.allclose(
        offsets[index], expected, atol=1e-8, rtol=0
    ):
        raise ValueError("PyGTide and ERFA disagree on TT minus UTC")


def _blocks(days):
    """Bound grid size and skip gaps between occupations."""
    breaks = np.flatnonzero(np.diff(days) > np.timedelta64(1, "D")) + 1

    for run in np.split(days, breaks):
        for offset in range(0, len(run), 366):
            yield run[offset : offset + 366]


def _synthesize(epochs, station, latitude, worker):
    """Interpolate each block into the original observation order."""
    dates = epochs.astype("datetime64[D]")
    days = np.unique(dates)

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

        _check_offsets(worker.directory / "etddt.dat", grid_days, worker.table)
        values, groups = worker.periodic(station, latitude, start, hours, step)

        periodic[take] = np.interp(
            seconds, np.arange(len(values)) * step, values, left=np.nan, right=np.nan
        )
        # Quality can only decrease with time. The last observation day
        # already accounts for its following interpolation midnight.
        status = worker.table.status(Time(block[-1], scale="utc")).item()
        blocks.append(
            dict(
                start_utc=start.isoformat(),
                hours=hours,
                step_s=step,
                earth_orientation_status=status,
                groups=groups,
            )
        )

    return periodic, blocks


def predict(time, latitude_deg, longitude_deg, height_m, *, earth_orientation="final"):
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
    earth_orientation : {'final', 'rapid', 'predicted'}, optional
        Require final IERS B values by default. The other choices allow
        subsequent IERS A observations or both observations and forecasts.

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
    Final IERS B and any requested IERS A extension supply daily UT1 minus
    UTC for the tidal phases. The last UTC midnight is reserved for grid
    interpolation. PyGTide's TT minus UTC offsets must agree with ERFA at
    each grid midnight. The calculation runs without automatic downloads.

    A single child process serves one IERS snapshot at a time. Calls are
    serialized. The worker owns a temporary copy of the catalogue and time
    files until the snapshot changes or the interpreter exits.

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

    with _LOCK:
        if np.any(time < Time("1972-01-01", scale="utc")):
            raise ValueError("The correction requires UTC dates from 1972 onwards")

        table = select_earth_orientation(
            time, earth_orientation, component="ut1", previous_day=True
        )

        if (time.ymdhms.second >= 60).any():
            raise ValueError("PyGTide cannot represent a UTC leap second")

        # Converting UTC to TT can trigger a leap-second update in Astropy.
        with iers.conf.set_temp("auto_download", False):
            tt = time.tt
        centuries = (tt.jd1 - 2451545.0 + tt.jd2) / 36525
        latitude, permanent = station_response(latitude_deg, height_m, centuries)

        worker = _get_worker(table)
        try:
            periodic, blocks = _synthesize(time.datetime64, station, latitude, worker)
        except BaseException:
            _close_worker()
            raise

        inputs = worker.inputs.copy()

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
        "earth_orientation": table.metadata,
        "inputs_sha256": inputs,
        "blocks": blocks,
    }
