"""Run ETERNA in a fresh interpreter with a single Earth orientation table."""

import json
import os
import sys
import warnings
from datetime import datetime
from itertools import pairwise

import numpy as np
import pandas as pd
import pygtide
from pygtide import etpred

from ._response import gravimetric_factor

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


def _engine():
    """Bind a new PyGTide wrapper to the worker's private data directory."""
    engine = pygtide.pygtide(msg=False)

    # Each constructor resets COMDIR to the package directory. Use a short
    # relative path so Fortran never has to encode the temporary path.
    engine.data_dir = "." + os.sep
    etpred.params.comdir = engine.data_dir.ljust(1024)
    etpred.init()
    engine.etpolut1_start = datetime.strptime(str(etpred.inout.etpol_start), "%Y%m%d")
    engine.etpolut1_end = datetime.strptime(str(etpred.inout.etpol_end), "%Y%m%d")

    return engine


def _periodic(station, latitude, start, hours, step):
    """Synthesize the periodic correction in µGal on one regular UTC grid."""

    def run(groups=None):
        engine = _engine()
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
    values = -result["Signal [nm/s**2]"].to_numpy() / 10
    if not np.isfinite(values).all():
        raise RuntimeError("Incomplete solid Earth tide prediction")

    return values, groups


def _serve():
    # The parent checks TT minus UTC for every requested grid midnight.
    warnings.filterwarnings(
        "ignore",
        message="Please consider updating the leap second database 'etddt.dat'",
        category=UserWarning,
        module="pygtide.core",
    )

    for line in sys.stdin:
        station, latitude, start, hours, step = json.loads(line)
        try:
            values, groups = _periodic(
                station, latitude, pd.Timestamp(start), hours, step
            )
        except (ValueError, RuntimeError) as exc:
            print(
                json.dumps({"error": type(exc).__name__, "message": str(exc)}),
                flush=True,
            )
            continue

        print(
            json.dumps({"groups": groups, "values": values.tolist()}, allow_nan=False),
            flush=True,
        )


if __name__ == "__main__":
    _serve()
