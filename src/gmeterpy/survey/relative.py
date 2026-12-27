"""Keep indications, original row identities and field review together."""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from thegeodesy.metrology import Quantity

from .stations import StationAssignment, _assigned, _clusters, _sequences


def _label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty {name}")
    return value.strip()


@dataclass(frozen=True, slots=True, eq=False)
class RelativeObservations:
    """One physical loop with a reversible selection of its readings.

    Start with ``reader.native.observations(...)``. Each instance includes
    accepted and rejected readings. Methods return a new collection.
    IDs identify readings, while acquisition numbers order them. Neither
    depends on an edited station assignment or the receiving file order.

    Attributes
    ----------
    loop, instrument, serial : str
        Declared loop label, model and meter identity.
    active_corrections : tuple of str
        Signed additive terms in the imported result.
    gravity : thegeodesy.metrology.Quantity
        Downward-positive indications in mGal, shape ``(n,)``, in table
        order. A relative indication includes the instrument zero.
    assignments : tuple of StationAssignment
        Field interpretations in decision order. Empty before confirmation.
    """

    loop: str
    instrument: str
    serial: str
    active_corrections: tuple[str, ...]
    gravity: Quantity
    _table: pd.DataFrame = field(repr=False)
    _sources: dict = field(repr=False)
    _origin: tuple = field(repr=False)
    _last_number: int = field(repr=False)
    assignments: tuple[StationAssignment, ...] = field(default=(), repr=False)

    @property
    def table(self):
        """Detached rows including UTC, original channels and decision history."""
        return self._table.copy()

    @property
    def ids(self):
        """All observation IDs in the current row order."""
        return tuple(self._table.id)

    @property
    def accepted(self):
        """IDs of retained readings in the current row order."""
        return tuple(self._table.loc[self._table.accepted, "id"])

    @property
    def origin(self):
        """UTC epoch at the earliest acquisition number before selection."""
        return self._origin[1]

    def _positions(self, ids):
        if isinstance(ids, str):
            ids = [ids]
        ids = tuple(ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Expected nonempty, distinct reading IDs")
        positions = pd.Index(self._table.id).get_indexer(ids)
        if (positions < 0).any():
            raise KeyError("Unknown reading ID")
        return positions

    def source(self, reading_id):
        """Return the original export containing the specified reading ID."""
        (i,) = self._positions([reading_id])
        return self._sources[self._table.source.iloc[i]]

    def take(self, ids):
        """Extract a fragment or reorder a collection without editing decisions.

        Parameters
        ----------
        ids : iterable of str
            Nonempty sequence of distinct reading IDs in the desired order.

        Returns
        -------
        RelativeObservations
            Selected rows, their original numbers and the same uncertainty
            sources. To retain omitted rows for review use ``reject``.

        Raises
        ------
        KeyError, ValueError
            For unknown IDs, duplicates or an empty selection.
        """
        positions = self._positions(ids)
        table = self._table.iloc[positions].reset_index(drop=True)
        sources = {key: self._sources[key] for key in table.source.unique()}
        return replace(
            self, _table=table, gravity=self.gravity[positions], _sources=sources
        )

    @classmethod
    def combine(cls, parts):
        """Reassemble disjoint fragments of one loop in acquisition order.

        Parameters
        ----------
        parts : iterable of RelativeObservations
            One or more fragments with matching meter, loop and active
            correction names. Confirm the corrections and instrument state
            are comparable before combining independent exports.

        Returns
        -------
        RelativeObservations
            Joint selection retaining all signed responses, histories,
            source rows and the earliest original time origin.

        Raises
        ------
        ValueError
            For missing fragments, incompatible settings, overlapping
            numbers or reuse of a row from the same source file.
        """
        parts = tuple(parts)
        if not parts or not all(isinstance(p, cls) for p in parts):
            raise ValueError("Expected fragments of a relative loop")
        first = parts[0]
        if (
            len({(p.loop, p.instrument, p.serial, p.active_corrections) for p in parts})
            != 1
        ):
            raise ValueError("Incompatible loop, meter or correction choices")
        if any(p.assignments != first.assignments for p in parts):
            raise ValueError(
                "Combine the fragments before assigning setups or use the same assignment"
            )
        table = pd.concat([p._table for p in parts], ignore_index=True)
        if (
            table.number.duplicated().any()
            or table.id.duplicated().any()
            or table.duplicated(["source", "source_line"]).any()
        ):
            raise ValueError("Overlapping acquisition numbers or reused source rows")

        # Several fragments can refer to the same file. Its original
        # numbering, clock convention and import result must be unique.
        convention = table[["source", "source_first", "utc_offset_s"]].drop_duplicates()
        if convention.source.duplicated().any():
            raise ValueError("Conflicting numbering or clock offset for one source")
        sources = {}
        for part in parts:
            for key, record in part._sources.items():
                previous = sources.setdefault(key, record)
                if record is not previous and not record.table.equals(previous.table):
                    raise ValueError("Conflicting reductions for one source")

        gravity = Quantity.stack(
            p.gravity[i] for p in parts for i in range(len(p._table))
        )
        joined = replace(
            first,
            _table=table,
            gravity=gravity,
            _sources=sources,
            _origin=min(p._origin for p in parts),
            _last_number=max(p._last_number for p in parts),
        )
        return joined.take(table.sort_values("number").id)

    def _review(self, ids, accepted, reason):
        reason = _label(reason, "reason")
        positions = self._positions(ids)
        table = self.table
        if np.any(table.accepted.iloc[positions] == accepted):
            raise ValueError("Reading already has this selection state")
        for i in positions:
            table.at[i, "decisions"] += ((accepted, reason),)
            table.at[i, "accepted"] = accepted
        return replace(self, _table=table)

    def reject(self, ids, *, reason):
        """Exclude retained readings while keeping their original rows.

        Parameters
        ----------
        ids : str or iterable of str
            One or more distinct accepted IDs.
        reason : str
            Nonempty reason recorded against each reading.

        Returns
        -------
        RelativeObservations
            New selection with an appended ``(False, reason)`` decision
            per affected row. No uncertainty or time origin changes.

        Raises
        ------
        KeyError, ValueError
            For unknown, repeated or already rejected IDs, or an empty
            selection or reason. The whole edit must be valid.
        """
        return self._review(ids, False, reason)

    def accept(self, ids, *, reason):
        """Reinstate previously rejected readings by ID.

        Parameters
        ----------
        ids : str or iterable of str
            One or more distinct rejected IDs.
        reason : str
            Nonempty justification for reinstatement.

        Returns
        -------
        RelativeObservations
            New selection preserving previous reasons and appending
            ``(True, reason)`` to each revised row.

        Raises
        ------
        KeyError, ValueError
            For unknown, repeated or already accepted IDs, or an empty
            selection or reason.
        """
        return self._review(ids, True, reason)

    def cluster(self, k, *, channel="g_result", seed=0):
        """Suggest gravity groups independently of station codes and gaps.

        Parameters
        ----------
        k : int
            Group count, from one to the number of distinct accepted values.
        channel : {'g_result', 'g_vendor'}, optional
            Initial recalculation (default) or printed gravity, in mGal.
        seed : int, optional
            Seed for 20 local random starts at distinct levels. Default 0.

        Returns
        -------
        pandas.DataFrame
            All reading IDs, codes, gravity, suggested one-based groups
            ordered by centre, centres and absolute distances in mGal.
            The attributes record the channel, seed and group count.

        Raises
        ------
        ValueError
            For invalid inputs or insufficient distinct data.

        Notes
        -----
        Only accepted readings determine the centres. Excluded readings
        are assigned to the nearest centre for inspection. Drift, height
        and resets can separate readings of one point, and different
        stations can have equal gravity. Confirm against field evidence
        with ``assign``. No station or setup is changed here.
        """
        return _clusters(self._table, k, channel, seed)

    def sequences(self, gap):
        """Inspect possible installation boundaries using time alone.

        Parameters
        ----------
        gap : pint.Quantity
            Positive finite interval, for example five minutes.

        Returns
        -------
        pandas.DataFrame
            In acquisition order, elapsed seconds, sequence starting at
            one, missing-row flag and clock warning for repeated or
            reversed times. A gap strictly exceeding the limit or missing
            acquisition numbers starts a sequence. Includes rejected rows.

        Raises
        ------
        ValueError
            If the threshold is invalid.
        """
        return _sequences(self._table, gap)

    def assign(self, points=None, *, starts=(), reason):
        """Confirm a complete station layout against the field record.

        Parameters
        ----------
        points : mapping of str to str, optional
            Reading ID to physical point. Each omitted ID uses its original
            station code, including when replacing a previous assignment.
        starts : iterable of str, optional
            IDs beginning additional installations at the same point.
            Point changes always begin a new setup. Defaults to none.
        reason : str
            Field evidence supporting this complete interpretation.

        Returns
        -------
        RelativeObservations
            New collection with ``point``, one-based ``setup`` and within-
            setup ``sample``. Preserves codes, selection and previous layouts.
            Numbering uses all readings in acquisition order.

        Raises
        ------
        KeyError, ValueError
            For unknown IDs, missing point labels, acquisition gaps,
            duplicate starts or a blank reason.
        """
        if len(self._table) != self._last_number - self._origin[0] + 1:
            raise ValueError("Assign a complete traverse before taking fragments")
        points = {} if points is None else dict(points)
        starts = (starts,) if isinstance(starts, str) else tuple(starts)
        if points:
            self._positions(points)
        if starts:
            self._positions(starts)
        table = self.table
        plan = _assigned(table, points, set(starts), _label(reason, "reason"))
        return replace(self, _table=table, assignments=(*self.assignments, plan))

    def summary(self):
        """Summarize confirmed setups without merging later visits.

        Returns
        -------
        pandas.DataFrame
            Per setup, point, first and last UTC epochs in acquisition
            order, recorded and accepted counts, arithmetic mean and
            sample standard deviation of accepted gravity in mGal.
            The mean is missing for an empty selection, the scatter
            for fewer than two accepted readings.

        Raises
        ------
        ValueError
            If no station layout has been confirmed.
        """
        if not self.assignments:
            raise ValueError("Assign stations before summarizing setups")
        table = self._table.sort_values("number")
        table["retained"] = table.g_result.where(table.accepted)
        return table.groupby("setup", as_index=False).agg(
            point=("point", "first"),
            start=("utc", "first"),
            end=("utc", "last"),
            recorded=("id", "size"),
            accepted=("accepted", "sum"),
            mean_mgal=("retained", "mean"),
            scatter_mgal=("retained", "std"),
        )
