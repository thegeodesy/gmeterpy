"""Bind fixed empirical variances to the original fitted observation basis."""

from dataclasses import dataclass
from uuid import UUID

import numpy as np
from scipy import sparse

import gmeterpy.units as u
from gmeterpy.uncertainty import Quantity
from gmeterpy.uncertainty.quantity import _Source

from .repeatability import DropRepeatability, SeriesRepeatability


@dataclass(frozen=True, kw_only=True)
class RepeatabilityModel:
    """Fixed variance estimates for one fitted occupation.

    Obtained from `GABLRevision.with_repeatability`. These assignments are
    carried through subsequent screening without estimating new scales.

    Attributes
    ----------
    source_id : UUID
        Identity of the original fitted trajectories.
    revision_ids : tuple of UUID
        Revisions supplying the empirical evidence, including pooled visits.
    membership : tuple
        Pairs of original drop ID and (session, series), including exclusions.
    drop_variances : tuple
        Pairs of (session, series) and nonnegative additional variance per
        independent drop, in µGal². Fully excluded series have no estimate.
    series_variance : float or None
        Additional variance in µGal² shared within each physical series,
        independent between series. None for a drop-only assessment.
    """

    source_id: UUID
    revision_ids: tuple
    membership: tuple
    drop_variances: tuple
    series_variance: float | None

    def __post_init__(self):
        object.__setattr__(self, "revision_ids", tuple(self.revision_ids))
        object.__setattr__(
            self,
            "membership",
            tuple((tuple(key), tuple(group)) for key, group in self.membership),
        )
        object.__setattr__(
            self,
            "drop_variances",
            tuple((tuple(group), variance) for group, variance in self.drop_variances),
        )
        if (
            not isinstance(self.source_id, UUID)
            or not self.revision_ids
            or not all(isinstance(key, UUID) for key in self.revision_ids)
            or len(set(self.revision_ids)) != len(self.revision_ids)
        ):
            raise ValueError("Invalid repeatability provenance")

        groups = dict(self.membership)
        variances = dict(self.drop_variances)
        if (
            not variances
            or any(len(key) != 3 or len(group) != 2 for key, group in self.membership)
            or len(groups) != len(self.membership)
            or len(variances) != len(self.drop_variances)
            or not set(variances).issubset(groups.values())
        ):
            raise ValueError("Invalid repeatability groups")
        values = list(variances.values())
        if self.series_variance is not None:
            values.append(self.series_variance)
        if any(
            not isinstance(v, (int, float))
            or isinstance(v, bool)
            or not np.isfinite(v)
            or v < 0
            for v in values
        ):
            raise ValueError("Expected nonnegative finite repeatability variances")


def _membership(rows):
    return {row.id: (row.seance, row.series) for row in rows.itertuples()}


def assign(revision, result):
    """Bind only estimates derived from the exact unaugmented revision."""
    if isinstance(result, DropRepeatability):
        estimates = [result]
        variance = None
    elif isinstance(result, SeriesRepeatability):
        estimates = list(result.drops.values())
        variance = float(result.variance.value)
    else:
        raise TypeError("Expected DropRepeatability or SeriesRepeatability")
    by_id = {d._diagnostics.revision_id: d for d in estimates}
    if revision.record.id not in by_id:
        raise ValueError("Repeatability estimates belong to a different revision")
    rows = by_id[revision.record.id].table
    return RepeatabilityModel(
        source_id=revision._project._source_id,
        revision_ids=tuple(by_id),
        membership=tuple(_membership(revision.drop_contributions).items()),
        drop_variances=tuple(zip(rows.id, rows.added_ugal2, strict=True)),
        series_variance=variance,
    )


def validate_step(parent, inputs, operation):
    """Allow assignment on the reviewed parent and reuse of fixed scales."""
    model = getattr(inputs, "repeatability", None)
    previous = getattr(parent._inputs, "repeatability", None) if parent else None
    if operation == "repeatability":
        if (
            parent is None
            or previous is not None
            or not isinstance(model, RepeatabilityModel)
            or parent.record.id not in model.revision_ids
        ):
            raise ValueError("Inconsistent repeatability history")
    elif model is not None and (
        not isinstance(model, RepeatabilityModel) or model != previous
    ):
        raise ValueError("Assign new empirical components with with_repeatability")


def validate(model, source_id, rows):
    """Reject assignments incompatible with the current fit or grouping."""
    if not isinstance(model, RepeatabilityModel):
        raise TypeError("Expected a RepeatabilityModel")
    groups = _membership(rows)
    if model.source_id != source_id or dict(model.membership) != groups:
        raise ValueError("Repeatability requires the original fitted drops and groups")
    available = dict(model.drop_variances)
    if any(groups[key] not in available for key in rows.id[rows.accepted]):
        raise ValueError("No drop repeatability estimate for a reinstated series")


def errors(model, inputs, rows):
    """Project the saved scales on stable drop and series source columns."""
    validate(model, inputs.scope, rows)
    # Index all original fits before selecting. The first original position
    # represents an independent series offset, even if that drop is excluded.
    groups = dict(model.membership)
    variances = dict(model.drop_variances)
    first = {}
    drop_std = []
    for key, position in zip(rows.id, inputs.positions, strict=True):
        group = groups[key]
        first[group] = min(first.get(group, position), position)
        drop_std.append(np.sqrt(variances.get(group, 0.0)))
    series_column = [first[groups[key]] for key in rows.id]
    n = len(rows)
    effects = {}

    def add(name, values, positions):
        source = _Source(name, True, (inputs.scope, name))
        effects[source] = sparse.csr_matrix(
            (values, (np.arange(n), positions)), shape=(n, inputs.count)
        )

    add("drop repeatability", drop_std, inputs.positions)
    if model.series_variance is not None:
        add(
            "series repeatability",
            np.full(n, np.sqrt(model.series_variance)),
            series_column,
        )
    return Quantity._from(np.zeros(n) * u.uGal, effects)
