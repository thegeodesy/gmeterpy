"""Conditional GABL scatter estimates from contrasts within physical groups."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import fsum
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

if TYPE_CHECKING:
    from gmeterpy.analysis import Occupations

    from .diagnostics import GABLDiagnostics


def _moments(gravity):
    """Sample variance and its expectation from existing signed responses."""
    # Referencing the first observation removes even an unresolved common
    # offset exactly. Centering the differences gives the same scatter.
    delta = gravity - gravity[0]
    if missing := delta.uncertainty.missing:
        raise ValueError(f"Unresolved contrast uncertainty: {', '.join(missing)}")

    values = delta.nominal.m_as(u.uGal)
    n = len(values)
    observed = np.var(values, ddof=1)
    modeled = 0.0
    for matrix in delta.responses.values():
        # tr(C) - sum(C)/n, with C = S S^T. Avoid forming a dense n by n matrix.
        sums = np.asarray(matrix.sum(axis=0)).ravel()
        modeled += matrix.multiply(matrix).sum() - sums @ sums / n

    if not np.isfinite([observed, modeled]).all():
        raise ValueError("Nonfinite repeatability variance")
    return observed, modeled / (n - 1)


@dataclass(frozen=True, eq=False)
class DropRepeatability:
    """Within-series scatter in excess of the existing drop uncertainties.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per contributing physical series, in diagnostic order.
        Variances in µGal² are observed, modeled, signed excess and proposed
        independent additional variance per drop (`added_ugal2`).
        `mean_ugal2` is the latter's contribution to the series mean.
        Counts and dimensionless occupation weights refer to accepted drops.
    pooled : pandas.Series
        Signed moments across the occupation, weighted by degrees of freedom.
    occupation_variance : pint.Quantity
        Additional variance of the occupation mean in µGal² under the
        independent drop scenario, conditional on the original weights.

    Notes
    -----
    Each series has its own nonnegative proposed component. The signed
    excess is retained even when negative. These diagnostics do not
    change the reduction or identify errors common to an entire series.
    """

    _diagnostics: GABLDiagnostics = field(repr=False)
    _table: pd.DataFrame = field(repr=False)

    @property
    def table(self) -> pd.DataFrame:
        """Return a detached table of within-series estimates."""
        return self._table.copy()

    @property
    def pooled(self) -> pd.Series:
        """Return pooled signed moments and the total contrast count."""
        rows = self._table
        cols = ["observed_ugal2", "modeled_ugal2", "excess_ugal2"]
        return pd.Series(
            dict(
                dof=rows.dof.sum(),
                **{col: np.average(rows[col], weights=rows.dof) for col in cols},
            )
        )

    def lags(self, edges: u.Quantity) -> pd.DataFrame:
        """Inspect differences and correlation of drops within each series.

        Parameters
        ----------
        edges : pint.Quantity
            Increasing finite nonnegative time boundaries. Each bin
            includes its left endpoint and excludes its right endpoint.

        Returns
        -------
        pandas.DataFrame
            Pair count, mean separation in seconds, observed and modeled
            half squared differences and their excess in µGal². Correlation
            is twice the sum of paired products divided by the sum of both
            squared endpoints, after centering on each series mean. Empty
            bins and undefined correlations have NaN estimates.

        Raises
        ------
        TypeError, ValueError
            If the time boundaries are invalid.

        Notes
        -----
        Uses UTC timestamp gaps including across exclusions. Timestamp
        arithmetic omits leap seconds. Centering can
        induce negative correlation in short series. Pairs reuse drops.
        This is a descriptive check only and changes no weights.
        """
        d = self._diagnostics
        positions = {key: i for i, key in enumerate(d.drops._rows.id)}
        groups = ([positions[key] for key in ids] for ids in d.series._rows.drop_ids)
        return _lags(edges, ((d.drops, ix, None) for ix in groups))

    @property
    def occupation_variance(self) -> u.Quantity:
        """Return the projected independent drop contribution in µGal²."""
        rows = self._table
        return (rows.weight**2 @ rows.mean_ugal2) * u.uGal**2


def drop_repeatability(diagnostics):
    """Estimate independent excess drop variance for each physical series."""
    drops = diagnostics.drops
    index = {key: i for i, key in enumerate(drops._rows.id)}
    weights = drops._rows.weight.to_numpy()
    records = []
    for row in diagnostics.series._rows.itertuples():
        positions = [index[key] for key in row.drop_ids]
        if len(positions) < 2:
            raise ValueError(f"Need two accepted drops in series {row.id!r}")
        observed, modeled = _moments(drops.gravity[positions])
        excess = observed - modeled
        added = max(excess, 0.0)
        normalized = weights[positions] / row.weight
        records.append(
            dict(
                id=row.id,
                accepted=row.accepted,
                dof=row.accepted - 1,
                weight=row.weight,
                observed_ugal2=observed,
                modeled_ugal2=modeled,
                excess_ugal2=excess,
                added_ugal2=added,
                mean_ugal2=added * (normalized @ normalized),
            )
        )
    return DropRepeatability(diagnostics, pd.DataFrame(records))


def _lags(edges, blocks):
    """Bin unordered pairs without forming an occupation covariance matrix."""
    if not isinstance(edges, u.Quantity):
        raise TypeError("Supply lag boundaries with time units")
    if np.ma.is_masked(edges.magnitude):
        raise ValueError("Masked lag boundary")
    limits = magnitude_in(edges, u.s)
    if (
        limits.ndim != 1
        or len(limits) < 2
        or not np.isrealobj(limits)
        or not np.isfinite(limits).all()
        or limits[0] < 0
        or (np.diff(limits) <= 0).any()
    ):
        raise ValueError("Expected increasing nonnegative finite lag boundaries")

    n = len(limits) - 1
    totals = np.zeros((6, n))
    for level, ix, extra in blocks:
        epochs = level._rows.epoch.iloc[ix]
        gravity = level.gravity[ix]
        y = gravity.nominal.magnitude
        residuals = y - y[0]
        residuals -= residuals.mean()
        # Limit the temporary difference vectors even for long series.
        for start in range(0, len(ix) - 1, max(1, 16384 // len(ix))):
            stop = min(len(ix) - 1, start + max(1, 16384 // len(ix)))
            i, j = np.triu_indices(stop - start, 1, len(ix) - start)
            i, j = i + start, j + start
            time = epochs.array
            seconds = np.asarray(abs(time[j] - time[i]).total_seconds())
            bins = np.searchsorted(limits, seconds, side="right") - 1
            keep = (bins >= 0) & (bins < n)
            if not keep.any():
                continue
            i, j = i[keep], j[keep]
            differences = gravity[i] - gravity[j]
            modeled = differences.uncertainty.std.magnitude**2
            if extra is not None:
                modeled += extra[i] + extra[j]
            a, b = residuals[i], residuals[j]
            for column, values in enumerate(
                (
                    None,
                    seconds[keep],
                    differences.nominal.magnitude**2 / 2,
                    modeled / 2,
                    2 * a * b,
                    a * a + b * b,
                )
            ):
                totals[column] += np.bincount(bins[keep], weights=values, minlength=n)

    count, elapsed, observed, modeled, products, squares = totals
    denom = np.where(count > 0, count, np.nan)
    return pd.DataFrame(
        dict(
            lower_s=limits[:-1],
            upper_s=limits[1:],
            pairs=count.astype(int),
            mean_lag_s=elapsed / denom,
            observed_ugal2=observed / denom,
            modeled_ugal2=modeled / denom,
            excess_ugal2=(observed - modeled) / denom,
            correlation=products / np.where(squares > 0, squares, np.nan),
        )
    )


def _sessions(drops):
    """Group series strictly within a visit and session."""
    for label, result in drops.items():
        level = result._diagnostics.series
        groups = {}
        for i, (session, _) in enumerate(level._rows.id):
            groups.setdefault(session, []).append(i)
        for session, ix in groups.items():
            if len(ix) > 1:
                yield label, session, level, ix, result._table.mean_ugal2.to_numpy()[ix]


def _pool(rows):
    """Keep inferred scales reproducible when the file order changes."""
    return fsum(rows.excess_ugal2 * rows.dof) / int(rows.dof.sum())


@dataclass(frozen=True, eq=False)
class SeriesRepeatability:
    """Unexplained variation of series means within sessions.

    Attributes
    ----------
    drops : dict
        Within-series estimates by visit label.
    table : pandas.DataFrame
        One row per visit and session contributing at least one contrast.
        Observed and modeled variances of series means, the part of the
        model from independent excess drops, signed excess and the pooled
        excess with that session omitted are all in µGal². A sole session
        has no leave-one-out estimate.
    excess : pint.Quantity
        Pooled signed excess in µGal², weighted by contrast counts.
    variance : pint.Quantity
        Candidate nonnegative variance in µGal² of an independent offset
        shared within each series. This is a diagnostic proposal.
    """

    _drops: dict[str, DropRepeatability] = field(repr=False)
    _table: pd.DataFrame = field(repr=False)

    @property
    def drops(self) -> dict[str, DropRepeatability]:
        """Return a copy of the drop estimates mapping."""
        return self._drops.copy()

    @property
    def table(self) -> pd.DataFrame:
        """Return a detached copy of the session diagnostics."""
        return self._table.copy()

    @property
    def excess(self) -> u.Quantity:
        """Return the signed pooled excess, retaining negative estimates."""
        return _pool(self._table) * u.uGal**2

    @property
    def variance(self) -> u.Quantity:
        """Return the positive part after pooling across sessions."""
        return max(0.0, self.excess.magnitude) * u.uGal**2

    def lags(self, edges: u.Quantity) -> pd.DataFrame:
        """Inspect time separation and correlation of series within sessions.

        Parameters
        ----------
        edges : pint.Quantity
            Finite increasing nonnegative lag boundaries, with time units.

        Returns
        -------
        pandas.DataFrame
            Same bins and columns as `DropRepeatability.lags`. Epochs
            use the original drop weights. Modeled semivariances in
            µGal² include projected independent excess drop errors.
            Centering within a session can induce negative correlation.

        Raises
        ------
        TypeError, ValueError
            If the supplied boundaries are invalid.
        """
        return _lags(
            edges,
            ((level, ix, noise) for _, _, level, ix, noise in _sessions(self._drops)),
        )


def series_repeatability(visits: Occupations) -> SeriesRepeatability:
    """Estimate pooled series noise from contrasts within GABL sessions.

    Parameters
    ----------
    visits : gmeterpy.analysis.Occupations
        One or more compatible fitted visits at a common reporting height.
        Pool only visits for which the same additional series variance
        is physically plausible.

    Returns
    -------
    SeriesRepeatability
        Session diagnostics and a proposed variance in µGal². Nominal
        gravity, uncertainty assignments and weights are unchanged.

    Raises
    ------
    TypeError, ValueError
        If a fitted collection is missing, any contributing series has
        fewer than two accepted drops, no session has two contributing
        series or relevant contrasts have unresolved uncertainty.

    Notes
    -----
    The sample variance of n series means includes the covariance of
    their original sources and the mean of their n excess drop variances
    projected to series means. Subtract both once. Pool the signed
    residuals with weights n − 1 before applying a zero lower bound.
    This assumes stable gravity within a session and independent excess
    errors. Screening and original weights are held fixed. A common
    session offset cancels in this calculation.

    Examples
    --------
    .. code-block:: python

        from gmeterpy.analysis import Occupations
        from gmeterpy.meters.gabl import series_repeatability

        visits = Occupations.from_files({"A": "a.gabl", "B": "b.gabl"})
        print(series_repeatability(visits).table)
    """
    from gmeterpy.analysis import Occupations

    if not isinstance(visits, Occupations):
        raise TypeError("Expected an Occupations collection")
    drops = {}
    for label, visit in visits.items():
        if visit.revision is None:
            raise ValueError(f"Need a fitted GABL revision for {label!r}")
        drops[label] = visit.revision.diagnostics().drop_repeatability()

    records = []
    for label, session, level, ix, noise in _sessions(drops):
        observed, physical = _moments(level.gravity[ix])
        modeled = physical + noise.mean()
        records.append(
            dict(
                visit=label,
                session=session,
                dof=len(ix) - 1,
                observed_ugal2=observed,
                modeled_ugal2=modeled,
                drop_ugal2=noise.mean(),
                excess_ugal2=observed - modeled,
            )
        )
    if not records:
        raise ValueError("Need a session with at least two contributing series")
    table = pd.DataFrame(records)
    table["omit_ugal2"] = [
        _pool(rest) if len(rest) else np.nan
        for rest in (table.drop(i) for i in table.index)
    ]
    return SeriesRepeatability(drops, table)
