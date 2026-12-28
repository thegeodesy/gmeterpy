"""Correlated relative ties from external or in-memory reductions."""

from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
import pandas as pd
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.survey.relative import _label

from .differences import _GravitySeries
from .loop_differences import LoopTies, _standard_errors


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class RelativeTieBlock(_GravitySeries):
    """One directed, correlated reduction at a declared reporting level.

    Parameters
    ----------
    name, epoch, reference : str
        Unique block name, survey epoch and provenance of the reduction.
    state : tuple of str
        Model, serial and continuity label. Reducing two traverses
        separately loses any meter zero shared between them.
    pairs : iterable of (str, str)
        Start and end mark for each entry of ``gravity``.
    gravity : thegeodesy.metrology.Quantity
        Vector of end-minus-start accelerations. Use the same source
        quantities across blocks to retain shared terms. Full covariance
        must be available for adjustment.
    height : pint.Quantity
        Common nominal reporting height above the local origins.
    height_datum, tide_system : str
        Local height datum and declared tide system.
    contributors : iterable of str
        Nonempty source observation IDs. Supply the original reading
        IDs when available. Otherwise use stable external identifiers
        and check for duplicate exports before adjustment.
    source_rows : iterable of (str, int), optional
        Source digest and line pairs, to detect renumbered imports.
    calibration_ids, calibration_rows : iterable, optional
        Observation IDs and source rows used by the scale calibration,
        when known. Defaults to empty.

    Raises
    ------
    ValueError
        For invalid metadata, shape, identifiers or directed endpoints.

    Notes
    -----
    Supply a nonredundant set of adjusted contrasts. The solver rejects
    singular covariance. External ties can include independent returns
    between the same marks if their covariance supports that interpretation.
    """

    name: str
    epoch: str
    reference: str
    state: tuple
    pairs: tuple
    gravity: Quantity
    height: u.Quantity
    height_datum: str
    tide_system: str
    contributors: tuple
    source_rows: tuple = field(default=(), repr=False)
    calibration_ids: tuple = field(default=(), repr=False)
    calibration_rows: tuple = field(default=(), repr=False)

    def __post_init__(self):
        for key in ("name", "epoch", "reference", "height_datum", "tide_system"):
            object.__setattr__(self, key, _label(getattr(self, key), key))
        if not isinstance(self.state, tuple) or len(self.state) != 3:
            raise ValueError("Supply model, serial and continuity state")
        object.__setattr__(self, "state", tuple(_label(x, "state") for x in self.state))
        if (
            not isinstance(self.height, u.Quantity)
            or self.height.ndim != 0
            or not np.isfinite(self.height.magnitude)
        ):
            raise ValueError("Specify one finite reporting height")
        height = self.height.to(u.m).copy()
        height.magnitude.setflags(write=False)
        object.__setattr__(self, "height", height)

        pairs = []
        for edge in self.pairs:
            if not isinstance(edge, (tuple, list)) or len(edge) != 2:
                raise ValueError("Specify directed start and end marks")
            a, b = (_label(v, "mark") for v in edge)
            if a == b:
                raise ValueError("A tie needs distinct endpoints")
            pairs.append((a, b))
        object.__setattr__(self, "pairs", tuple(pairs))
        if not isinstance(self.gravity, Quantity) or self.gravity.nominal.shape != (
            len(pairs),
        ):
            raise ValueError("Supply one gravity difference per tie")
        object.__setattr__(self, "gravity", self.gravity.to(u.uGal))
        for key in ("contributors", "calibration_ids"):
            ids = getattr(self, key)
            if isinstance(ids, str):
                raise ValueError("Supply a sequence of IDs")
            ids = tuple(_label(v, "contributor") for v in ids)
            if len(set(ids)) != len(ids) or (key == "contributors" and not ids):
                raise ValueError("Check source observation IDs")
            object.__setattr__(self, key, ids)
        for key in ("source_rows", "calibration_rows"):
            records = []
            for digest, line in getattr(self, key):
                if isinstance(line, bool) or not isinstance(line, Integral) or line < 1:
                    raise ValueError("Expected positive source lines")
                records.append((_label(digest, "source"), int(line)))
            if len(records) != len(set(records)):
                raise ValueError("Repeated source row")
            object.__setattr__(self, key, tuple(records))

    @classmethod
    def from_loop(cls, ties, *, name, epoch):
        """Retain calibrated loop differences and their shared sources.

        Parameters
        ----------
        ties : LoopTies
            Directed differences from ``fit_calibrated_traverse``.
        name, epoch : str
            Block identifier and field epoch.

        Returns
        -------
        RelativeTieBlock
            Differences at the reporting level including calibration
            and geometry uncertainty. Loop zero, drift information and
            internal residuals are omitted. For Huber fits only the local
            first-order responses are carried into the new adjustment.

        Raises
        ------
        ValueError
            If the loop lacks a calibrated reporting level.
        """
        if not isinstance(ties, LoopTies) or ties.fit.calibrated is None:
            raise ValueError("Supply ties from a calibrated traverse")
        item = ties.fit.calibrated
        table = ties.fit.table
        c = item.calibration
        noise = f", noise {item.noise.record.key}" if item.noise is not None else ""
        loss = ", Huber loss" if ties.fit.huber is not None else ""
        return cls(
            name=name,
            epoch=epoch,
            state=item.traverse.state,
            pairs=ties.pairs,
            gravity=ties.gravity,
            height=item.levels.height.nominal,
            height_datum=item.levels.height_datum,
            tide_system=item.traverse.tide_system,
            contributors=ties.reading_ids,
            source_rows=zip(table.source, table.source_line, strict=True),
            reference=f"{item.traverse.key}, calibration {c.key}, {c.reference}, "
            f"weighting {ties.fit.weighting}{loss}, linear drift {ties.fit.drift_rate is not None}{noise}",
            calibration_ids=c.contributors,
            calibration_rows=c.source_rows,
        )

    @property
    def table(self):
        """Detached input differences in µGal and their marginal standard uncertainties."""
        return pd.DataFrame(self.pairs, columns=["start", "end"]).assign(
            delta_ugal=self.gravity.nominal.magnitude,
            std_ugal=_standard_errors(self.gravity),
        )


def _validate_blocks(items, blocks, epoch):
    """Check the union of all field and calibration evidence before stacking."""
    if not all(isinstance(b, RelativeTieBlock) for b in blocks) or len(
        {b.name for b in blocks}
    ) != len(blocks):
        raise ValueError("Expected distinct named tie blocks")
    first = blocks[0]
    if items:
        level = items[0].levels
        tide = items[0].traverse.tide_system
        datum = level.height_datum
        height = level.height.nominal.magnitude
    else:
        tide, datum, height = (
            first.tide_system,
            first.height_datum,
            first.height.magnitude,
        )
    states = set()
    ids = set()
    sources = set()
    calibration_ids = set()
    calibration_rows = set()
    for item in items:
        t = item.traverse
        table = t.readings.table
        ids.update(t.readings.ids)
        sources.update(zip(table.source, table.source_line, strict=True))
        states.add(t.state)
        calibration_ids.update(item.calibration.contributors)
        calibration_rows.update(item.calibration.source_rows)
    for b in blocks:
        if (
            b.epoch != epoch
            or b.height_datum != datum
            or b.tide_system != tide
            or not np.isclose(
                b.height.magnitude, height, rtol=4 * np.finfo(float).eps, atol=0
            )
        ):
            raise ValueError("Check tie epoch, height, datum and tide system")
        if ids.intersection(b.contributors) or sources.intersection(b.source_rows):
            raise ValueError("Repeated evidence in readings or reduced ties")
        if b.state in states:
            raise ValueError("A reduced tie cannot preserve a shared meter zero")
        states.add(b.state)
        ids.update(b.contributors)
        sources.update(b.source_rows)
        calibration_ids.update(b.calibration_ids)
        calibration_rows.update(b.calibration_rows)
    if ids.intersection(calibration_ids) or sources.intersection(calibration_rows):
        raise ValueError("Calibration contributors overlap the tie network")
    return tuple(sorted(blocks, key=lambda b: b.name))


def _append_ties(blocks, points, terms, frames, values, reference):
    """Extend the raw design with directed incidence rows and no meter terms."""
    raw_count = len(values)
    endpoints = []
    for block in blocks:
        n = len(block.pairs)
        endpoints.extend(block.pairs)
        frames.append(
            pd.DataFrame(block.pairs, columns=["start", "end"]).assign(
                block=block.name,
                id=[f"tie:{block.name}:{i}" for i in range(n)],
                observed_ugal=block.gravity.nominal.magnitude,
            )
        )
        values.extend(block.gravity[i] for i in range(n))
    points = tuple(dict.fromkeys([*points, *(p for edge in endpoints for p in edge)]))
    tail = {}
    for k, column in terms.items():
        if k[0] != "gravity":
            tail[k] = np.r_[column, np.zeros(len(endpoints))]
    expanded = {}
    for p in points:
        if p != reference:
            k = ("gravity", p)
            head = terms.get(k, np.zeros(raw_count))
            expanded[k] = np.r_[head, [(b == p) - (a == p) for a, b in endpoints]]
    return points, expanded | tail
