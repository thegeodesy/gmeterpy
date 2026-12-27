"""Directed differences of related absolute gravity observations."""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from thegeodesy.metrology import Quantity

if TYPE_CHECKING:
    from .occupations import Occupations


class _GravitySeries:
    """Covariance operations on a vector of absolute or differential gravity."""

    def covariance(self, *, known_only: bool = False):
        """Return the joint covariance matrix in µGal² in table order.

        Parameters
        ----------
        known_only : bool, optional
            False requires a complete budget. True explicitly restricts
            the result to evaluated sources, excluding unresolved errors.

        Returns
        -------
        pint.Quantity
            Square (n, n) matrix, possibly singular. Redundant differences
            and exactly shared effects can reduce rank.

        Raises
        ------
        ValueError
            If any contributing source is unresolved and `known_only`
            is False.
        """
        return self.gravity.covariance(self.gravity, known_only=known_only)

    def correlation(self) -> np.ndarray:
        """Return dimensionless correlations in table order.

        Returns
        -------
        numpy.ndarray
            Square (n, n) matrix. Rows and columns with zero standard
            uncertainty have undefined correlation and contain NaN.

        Raises
        ------
        ValueError
            If any contributing source is unresolved.
        """
        covariance = self.covariance().magnitude
        std = np.sqrt(np.diag(covariance))
        scale = np.outer(std, std)
        return np.divide(
            covariance, scale, out=np.full_like(scale, np.nan), where=scale > 0
        )


def _check_pair(visits, start, end):
    for label in (start, end):
        if not isinstance(label, str):
            raise ValueError("Expected a string visit ID")
        if label not in visits:
            raise KeyError(f"Unknown occupation {label!r}")
    if start == end:
        raise ValueError("A difference requires two distinct visits")


def _directed_differences(visits, pairs, gravity):
    """Project a vector in visit order onto the requested directed pairs."""
    labels = {label: i for i, label in enumerate(visits)}
    if pairs is None:
        pairs = combinations(visits, 2)
    selected = []
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Supply (start, end) visit pairs")
        start, end = pair
        _check_pair(visits, start, end)
        selected.append((start, end))
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Supply at least one pair and each directed pair only once")

    first = [labels[a] for a, _ in selected]
    last = [labels[b] for _, b in selected]
    return tuple(selected), gravity[last] - gravity[first]


class OccupationDifferences(_GravitySeries):
    """Gravity at each end visit minus gravity at the start visit.

    Parameters
    ----------
    visits : Occupations
        Compatible observations at one point and reporting height.
    pairs : iterable of (str, str), optional
        Ordered (start, end) labels. The default takes each unordered
        pair once, directed from earlier to later in collection order.
        Collection order need not be chronological.

    Raises
    ------
    TypeError, KeyError, ValueError
        For an invalid collection, unknown visits, invalid or repeated
        pairs, or no differences.

    Notes
    -----
    The signed responses of the endpoints are subtracted before evaluating
    uncertainty. For an incidence matrix D with −1 at start and +1 at end,
    joint covariance is D C Dᵀ. This includes shared measurements and reuse
    of a visit across differences. The result conditions on the observed
    screening and weights and does not infer a physical cause.
    """

    def __init__(self, visits: Occupations, pairs=None):
        from .occupations import Occupations

        if not isinstance(visits, Occupations):
            raise TypeError("Supply an Occupations collection")
        self._pairs, self._gravity = _directed_differences(
            visits, pairs, visits.gravity
        )

    @property
    def pairs(self) -> tuple[tuple[str, str], ...]:
        """Directed visit pairs in the order of the gravity vector."""
        return self._pairs

    @property
    def gravity(self) -> Quantity:
        """Vector of signed end minus start differences in µGal."""
        return self._gravity

    @property
    def table(self) -> pd.DataFrame:
        """Return labels, signed differences and standard uncertainties.

        Each row corresponds to one directed pair. Gravity and standard
        uncertainty are in µGal. The known subtotal excludes unresolved
        sources. The combined value is missing if any remain.
        """
        rows = []
        for i, (start, end) in enumerate(self.pairs):
            delta = self.gravity[i]
            budget = delta.uncertainty
            rows.append(
                dict(
                    start=start,
                    end=end,
                    delta_ugal=float(delta.nominal.magnitude),
                    known_std_ugal=float(budget.known_std.magnitude),
                    std_ugal=np.nan if budget.missing else float(budget.std.magnitude),
                    missing=budget.missing,
                )
            )
        return pd.DataFrame(rows)


def _source_table(before, after):
    """Compare the same signed source columns at the two endpoints."""
    change = after - before
    rows = []
    start, end = before.responses, after.responses
    for source, delta in change.responses.items():
        first = start.get(source)
        last = end.get(source)
        shared = (
            first is not None
            and last is not None
            and bool(np.intersect1d(first.nonzero()[1], last.nonzero()[1]).size)
        )
        covariance = 0.0
        if shared:
            covariance = (first @ last.T)[0, 0] if source.known else np.nan
        missing = not source.known and bool(delta.count_nonzero())
        rows.append(
            (
                source.key,
                source.name,
                source.known,
                shared,
                _magnitude(first, source.known),
                _magnitude(last, source.known),
                covariance,
                shared and not delta.count_nonzero(),
                delta[0, 0] if source.known and delta.shape[1] == 1 else np.nan,
                _magnitude(delta, source.known),
                missing,
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "source_id",
            "source",
            "known",
            "shared",
            "start_std_ugal",
            "end_std_ugal",
            "covariance_ugal2",
            "cancels",
            "signed_ugal",
            "std_ugal",
            "missing",
        ],
    )


def _magnitude(response, known):
    if response is None or not response.count_nonzero():
        return 0.0
    return np.linalg.norm(response.data) if known else np.nan
