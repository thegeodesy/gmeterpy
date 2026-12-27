"""Keep indications, original row identities and field review together."""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from gmeterpy.uncertainty import Quantity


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
    gravity : gmeterpy.Quantity
        Downward-positive indications in mGal, shape ``(n,)``, in table
        order. A relative indication includes the instrument zero.
    """

    loop: str
    instrument: str
    serial: str
    active_corrections: tuple[str, ...]
    gravity: Quantity
    _table: pd.DataFrame = field(repr=False)
    _sources: dict = field(repr=False)
    _origin: tuple = field(repr=False)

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
