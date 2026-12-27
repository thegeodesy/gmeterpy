"""Projected loop results, with dependence on the original indications."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from astropy import units as u
from scipy import sparse

from gmeterpy.uncertainty import Quantity
from gmeterpy.uncertainty.quantity import _combine

from .differences import _directed_differences, _GravitySeries

if TYPE_CHECKING:
    from .relative import LoopAdjustment


def _standard_errors(vector):
    """Retain an unknown standard uncertainty as missing in summary tables."""
    if not vector.uncertainty.missing:
        return vector.uncertainty.std.value
    return [
        np.nan
        if vector[i].uncertainty.missing
        else float(vector[i].uncertainty.std.value)
        for i in range(vector.nominal.size)
    ]


@dataclass(frozen=True, slots=True, eq=False)
class LoopTies(_GravitySeries):
    """Adjusted end-minus-start gravity differences from a single fit.

    Attributes
    ----------
    fit : LoopAdjustment
        Source adjustment with the reading IDs, selection and geometry.
    pairs : tuple of (str, str)
        Directed point pairs in output order.
    gravity : Quantity
        Differences in µGal, shape (n,). Retains the same sources as
        the fit. Use ``covariance()`` for the complete n by n matrix.

    Notes
    -----
    The projection has a minus one at the start and a plus one at the
    end. Ties can share a station, fitted drift and individual readings.
    A circuit of these fitted differences closes by construction. Use
    ``fit.closures()`` to assess the measured returns instead.
    """

    fit: LoopAdjustment = field(repr=False)
    pairs: tuple[tuple[str, str], ...]
    gravity: Quantity

    @property
    def table(self):
        """Directed endpoints, height in metres when supplied, differences and errors."""
        rows = self.fit.table
        table = pd.DataFrame(self.pairs, columns=["start", "end"])
        if "height_m" in rows:
            heights = rows.groupby("point").height_m.first()
            for endpoint in ("start", "end"):
                table[endpoint + "_m"] = table[endpoint].map(heights)
        table["delta_ugal"] = self.gravity.nominal.value
        table["std_ugal"] = _standard_errors(self.gravity)
        return table

    @property
    def reading_ids(self):
        """Accepted evidence for this fit, including readings shared between ties."""
        return tuple(self.fit.table.id)


def _ties(fit, pairs):
    if pairs is None:
        pairs = pairwise(fit.points)
    selected, delta = _directed_differences(fit.points, pairs, fit.indications)
    return LoopTies(fit, selected, delta)


@dataclass(frozen=True, slots=True, eq=False)
class LoopClosures:
    """Repeat-visit discrepancies and a basis of drift-free closures.

    Attributes
    ----------
    fit : LoopAdjustment
        Source of the active indications, weights and any fitted drift.
    raw_returns : Quantity or None
        Each later setup mean minus the first at its point in µGal,
        shape (r,), before removing fitted drift. None without returns.
    returns : Quantity or None
        Same vector after removing fitted drift at the weighted mean
        times. Keeps the dependence between the rate and the readings.
    gravity : Quantity or None
        Vector of linearly independent closure contrasts in µGal, or
        None when the survey provides no such contrast. These contrasts
        can be statistically correlated.

    Notes
    -----
    Only setups with accepted observations enter the calculation.
    The rows of ``contrasts`` act on raw returns in table order. For a
    linear model eliminate the rate by subtracting the longest interval's
    return scaled by the ratio of elapsed hours. If all intervals vanish,
    or no rate was fitted, retain every raw return. Averaging within
    setups discards information about within-setup trends. This test
    complements the residuals on individual observations.
    """

    fit: LoopAdjustment = field(repr=False)
    raw_returns: Quantity | None
    returns: Quantity | None
    gravity: Quantity | None
    _table: pd.DataFrame = field(repr=False)
    _contrasts: np.ndarray = field(repr=False)

    @property
    def table(self):
        """Detached setup pairs, elapsed hours, raw and adjusted return diagnostics."""
        return self._table.copy()

    @property
    def contrasts(self):
        """Detached dimensionless closure matrix with one column per return."""
        return self._contrasts.copy()

    def covariance(self, *, known_only=False):
        """Return the full covariance of the independent closure contrasts.

        Parameters
        ----------
        known_only : bool, optional
            Restrict to evaluated sources when True. Defaults to False.

        Returns
        -------
        astropy.units.Quantity
            Joint covariance in µGal², shape (c, c) for c contrasts.
            An empty matrix means there is no independent check.

        Raises
        ------
        ValueError
            For unresolved contributions unless explicitly omitted.
        """
        if self.gravity is None:
            return np.empty((0, 0)) * u.uGal**2
        return self.gravity.covariance(self.gravity, known_only=known_only)


def _closure_basis(intervals, linear):
    basis = np.eye(len(intervals))
    if linear and np.any(intervals):
        pivot = int(np.argmax(np.abs(intervals)))
        keep = np.arange(len(intervals)) != pivot
        basis = basis[keep]
        basis[:, pivot] = -intervals[keep] / intervals[pivot]
    return basis


def _closures(fit):
    data = fit.table
    # Each installation has its own weighted mean, even at the same point.
    groups = data.groupby("setup", sort=False)
    weights = (data.weight / groups.weight.transform("sum")).to_numpy()
    setup_labels, setup_idx = np.unique(data.setup, return_inverse=True)
    means = sparse.csr_matrix(
        (weights, (setup_idx, np.arange(len(data)))),
        shape=(len(setup_labels), len(data)),
    )
    names = groups.point.first().to_numpy()
    # Anchor each mean at its first recorded epoch. A common timestamp
    # then cancels exactly even for different numbers of repeats.
    anchors = groups.utc.first()
    offsets = (data.utc - groups.utc.transform("first")).dt.total_seconds().to_numpy()
    shifts = means @ offsets
    pairs = []
    for point in fit.points:
        first, *later = np.flatnonzero(names == point)
        pairs.extend((first, j) for j in later)
    earlier = np.array([i for i, _ in pairs], dtype=int)
    later = np.array([j for _, j in pairs], dtype=int)
    span = (
        (
            anchors.iloc[later].reset_index(drop=True)
            - anchors.iloc[earlier].reset_index(drop=True)
        )
        .dt.total_seconds()
        .to_numpy()
    )
    intervals = span + (shifts[later] - shifts[earlier])
    # Bound rounding in the two normalized sums and final subtraction.
    scale = means @ np.abs(offsets)
    eps = np.finfo(float).eps
    tol = (
        (groups.size().max() + 5) * eps * (np.abs(span) + scale[later] + scale[earlier])
    )
    intervals[np.abs(intervals) <= tol] = 0.0
    intervals /= 3600.0
    table = pd.DataFrame(
        dict(
            point=names[earlier],
            start_setup=setup_labels[earlier],
            end_setup=setup_labels[later],
            elapsed_h=intervals,
        )
    )
    basis = _closure_basis(intervals, fit.drift_rate is not None)
    if not pairs:
        for key in ("raw_ugal", "raw_std_ugal", "return_ugal", "return_std_ugal"):
            table[key] = np.empty(0)
        return LoopClosures(fit, None, None, None, table, basis)

    # Cancel the large common meter indication before forming differences.
    transform = means[later] - means[earlier]
    levels = data.groupby("point").observed_ugal.transform("first")
    y = (data.observed_ugal - levels).to_numpy()
    raw = _combine((transform @ y) * u.uGal, (fit.values, transform))
    adjusted = raw
    if fit.drift_rate is not None:
        adjusted = raw - fit.drift_rate * (intervals * u.h)
    table["raw_ugal"] = raw.nominal.value
    table["raw_std_ugal"] = _standard_errors(raw)
    table["return_ugal"] = adjusted.nominal.value
    table["return_std_ugal"] = _standard_errors(adjusted)
    closures = None
    if len(basis):
        closures = _combine(
            basis @ raw.nominal.value * u.uGal, (raw, sparse.csr_matrix(basis))
        )
    return LoopClosures(fit, raw, adjusted, closures, table, basis)
