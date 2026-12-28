"""Repeat the occupation calculation with fixed trajectory fits and corrections."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING
from uuid import UUID

import numpy as np
import pandas as pd
from thegeodesy import u
from thegeodesy.metrology import Quantity, QuantityState

from gmeterpy.meters.gabl._pressure import drop_order

if TYPE_CHECKING:
    from .core import GABLProject
    from .uncertainty import GABLEstimate


@dataclass(frozen=True, slots=True, eq=False)
class GABLReplay:
    """Independent recalculation of one recorded occupation.

    Attributes
    ----------
    revision_id : UUID
        Identity of the revision being checked. Replay creates no child.
    project : GABLProject
        Detached working copy with the repeated screening, transfer and
        reduction. Downward gravity is in µGal.
    estimate : GABLEstimate or None
        Recalculated conditional estimate with its original source basis.
        None for a nominal-only revision.
    retained_corrections : tuple of str
        Signed columns held fixed, in summation order. A reference-height
        transfer is calculated separately after screening.
    differences : tuple of str
        Tables or estimate fields that differ from the recorded result.
        Comparisons are exact, including the order of observations and
        sparse uncertainty responses. Inspect these before using a result
        computed in a different numerical environment.
    """

    revision_id: UUID
    project: GABLProject = field(repr=False)
    estimate: GABLEstimate | None = field(repr=False)
    retained_corrections: tuple[str, ...]
    differences: tuple[str, ...]

    @property
    def matches(self) -> bool:
        """Whether all checked outputs agreed at the time of replay."""
        return not self.differences


def _same_quantity(saved, repeated):
    """Check the signed basis, including unresolved sources, without dense matrices."""
    if not isinstance(repeated, Quantity):
        return False
    a, b = QuantityState.capture(saved), QuantityState.capture(repeated)
    if (
        a.nominal.units != b.nominal.units
        or not np.array_equal(a.nominal.magnitude, b.nominal.magnitude)
        or len(a.effects) != len(b.effects)
    ):
        return False

    for left, right in zip(a.effects, b.effects, strict=True):
        if (
            left.key != right.key
            or left.name != right.name
            or left.known != right.known
            or left.width != right.width
            or not np.array_equal(left.indptr, right.indptr)
            or not np.array_equal(left.indices, right.indices)
            or not np.array_equal(left.data, right.data)
        ):
            return False
    return True


def _same(saved, repeated):
    if isinstance(saved, Quantity):
        return _same_quantity(saved, repeated)
    if isinstance(saved, pd.DataFrame):
        return saved.equals(repeated)
    return saved == repeated


def _check_pressure(project):
    """Check interpolation separately, keeping the inputs of the fixed correction."""
    reading = project._pressure_revisions.get("pres")
    if reading is None or reading.alignment is None:
        return

    alignment = reading.alignment
    values, repeated = alignment.series._align(project.index, alignment.limit * u.ns)
    ids = tuple(project._drop_ids())
    saved = reading.aligned(project, "pres", ids)
    if not _same_quantity(saved, values):
        yield "pressure"
    table = repeated.table(ids, np.arange(len(ids)))
    if not project.pressure_alignment.equals(table):
        yield "pressure_alignment"


def replay(revision):
    """Run the downstream reduction once, without evaluating any provider."""
    project = revision.project
    saved = revision._project
    differences = list(_check_pressure(project))
    if "g" not in project.data:
        raise ValueError("Replay requires gravity before corrections")
    project._sum_corrections()
    if not saved.data.g_result.equals(project.data.g_result):
        differences.append("g_result")
    project.reprocess()

    # Screening sorts by epoch. A completed occupation may have been
    # permuted before capture, and several drops can share the same epoch.
    ids = tuple(saved._drop_ids())
    current = tuple(project._drop_ids())
    if current != ids:
        project._data = project.data.iloc[drop_order(current, ids)].copy()

    for name in ("drop_review", "drop_contributions"):
        if not _same(getattr(revision, name), getattr(project, name)):
            differences.append(name)
    if not saved.group_means.equals(project.group_means):
        differences.append("group_means")
    for name in saved.occupation._fields:
        if not _same(
            getattr(saved.occupation, name), getattr(project.occupation, name)
        ):
            differences.append(f"occupation.{name}")
    if project.gravity != revision.gravity:
        differences.append("gravity")

    estimate = None
    if revision._estimate is not None:
        estimate = project.estimate(revision.inputs)
        for item in fields(estimate):
            name = (
                "calibration_assignments" if item.name == "_assignments" else item.name
            )
            if not _same(getattr(revision._estimate, name), getattr(estimate, name)):
                differences.append(f"estimate.{name}")

    return GABLReplay(
        revision.record.id,
        project,
        estimate,
        tuple(project.corrections),
        tuple(differences),
    )
