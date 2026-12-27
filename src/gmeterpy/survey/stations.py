"""Independent evidence for station and installation review."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans, vq
from thegeodesy import u
from thegeodesy.metrology import magnitude_in


@dataclass(frozen=True, slots=True)
class StationAssignment:
    """One complete field interpretation, including excluded observations.

    Attributes
    ----------
    reason : str
        Evidence used to identify the points and setup boundaries.
    layout : tuple
        Tuples of reading ID, point, setup and sample in acquisition
        order. Setup and sample numbers start at one.
    """

    reason: str
    layout: tuple


def _clusters(table, k, channel, seed):
    if channel not in ("g_result", "g_vendor"):
        raise ValueError("Choose g_result or g_vendor for gravity grouping")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    table = table.sort_values("number").reset_index(drop=True)
    values = table[channel].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Expected finite values in {channel}")
    selected = values[table.accepted.to_numpy()]
    if (
        isinstance(k, bool)
        or not isinstance(k, Integral)
        or not 1 <= k <= np.unique(selected).size
    ):
        raise ValueError("Expected 1 to the number of distinct accepted values for k")

    # Centre the values and use a dimensionless stopping tolerance.
    # Draw initial centres locally, independently of NumPy's global RNG.
    levels = np.unique(selected)
    origin = levels[0]
    scale = levels[-1] - origin or 1.0
    scaled = (selected - origin) / scale
    rng = np.random.default_rng(seed)
    best = (0.0, np.array([scaled.mean()])) if k == 1 else None
    for _ in range(0 if k == 1 else 20):
        initial = (rng.choice(levels, size=k, replace=False) - origin) / scale
        centres, _ = kmeans(scaled, initial, thresh=1e-10)
        _, residual = vq(scaled, centres)
        cost = residual @ residual
        if len(centres) == k and (best is None or cost < best[0]):
            best = cost, np.sort(centres)
    if best is None:
        raise ValueError("Could not recover the requested number of gravity groups")
    centres = best[1] * scale + origin
    labels, distance = vq(values, centres)
    result = table[["id", "number", "sid", "accepted", channel]].copy()
    result["group"] = labels + 1
    result["centre_mgal"] = centres[labels]
    result["distance_mgal"] = distance
    result.attrs.update(k=int(k), seed=int(seed), channel=channel)
    return result


def _sequences(table, gap):
    if not isinstance(gap, u.Quantity) or gap.ndim != 0:
        raise ValueError("Supply a scalar gap with time units")
    seconds = magnitude_in(gap, u.s)
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected a positive finite gap")
    result = table.sort_values("number")[["id", "number", "utc", "sid"]].reset_index(
        drop=True
    )
    result["elapsed_s"] = result.utc.diff().dt.total_seconds()
    result["clock_warning"] = result.elapsed_s <= 0
    result["missing_rows"] = result.number.diff() > 1
    result["sequence"] = (
        1 + ((result.elapsed_s > seconds) | result.missing_rows).cumsum()
    )
    return result


def _assigned(table, points, starts, reason):
    ordered = table.sort_values("number")
    layout = []
    previous = None
    setup = 0
    for row in ordered.itertuples():
        point = points.get(row.id, row.sid)
        if not isinstance(point, str) or not point.strip():
            raise ValueError(f"Supply a point for acquisition {row.number}")
        point = point.strip()
        if point != previous or row.id in starts:
            setup += 1
            sample = 0
        sample += 1
        layout.append((row.id, point, setup, sample))
        previous = point
    assignment = StationAssignment(reason, tuple(layout))
    labels = pd.DataFrame(layout, columns=["id", "point", "setup", "sample"]).set_index(
        "id"
    )
    table[["point", "setup", "sample"]] = labels.loc[table.id].reset_index(drop=True)
    return assignment
