"""Inspect contributions to a recorded occupation at several levels."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID

import numpy as np
import pandas as pd
from scipy import sparse

import gmeterpy.units as u
from gmeterpy.uncertainty import Quantity

from .repeatability import DropRepeatability, drop_repeatability
from .sessions import SessionEffects, session_effects


@dataclass(frozen=True, eq=False)
class GABLLevel:
    """One set of estimates in order of first accepted drop.

    Attributes
    ----------
    gravity : Quantity
        Downward gravity vector in µGal. The original source identities
        allow covariance with any other level or a related revision.
    table : pandas.DataFrame
        Detached rows aligned with `gravity`. Each row gives its ID,
        bearing, accepted drop IDs, accepted and recorded counts,
        dimensionless share of the occupation, weighted UTC epoch and
        gravity in µGal. Series IDs are (session, series) pairs.
    """

    gravity: Quantity
    _rows: pd.DataFrame = field(repr=False)

    @property
    def table(self) -> pd.DataFrame:
        """Return a copy of the aligned group metadata and nominal values."""
        return self._rows.copy()

    def covariance(self, *, known_only: bool = False) -> u.Quantity:
        """Return the joint covariance of these estimates in µGal².

        Parameters
        ----------
        known_only : bool, optional
            By default require a complete budget. True returns the subtotal
            from evaluated sources only.

        Returns
        -------
        astropy.units.Quantity
            Dense (n, n) matrix in table order. For large drop sets,
            select rows of `gravity` before requesting their covariance.

        Raises
        ------
        ValueError
            If a contributing source is unresolved and a full matrix was
            requested.
        """
        return self.gravity.covariance(self.gravity, known_only=known_only)


@dataclass(frozen=True, eq=False)
class GABLDiagnostics:
    """Recorded GABL estimates conditional on selection and weights.

    Attributes
    ----------
    revision_id : UUID
        Originating revision.
    drops, series, sessions, bearings : GABLLevel
        Contributing drops and their weighted means by physical group.
        Session and series estimates use their actual shares in the
        occupation, including when the processing grouped differently.
    membership : pandas.DataFrame
        All recorded contributions with original IDs, exclusions and
        zero weights for rejected observations.
    reference_height : astropy.units.Quantity or None
        Reporting height above the local datum in metres. None indicates
        values at the original effective heights.
    repeatability_assigned : bool
        True for a solution with empirical variance components.

    Notes
    -----
    Obtain the diagnostics from `GABLRevision.diagnostics`. Means at
    different effective heights can include a physical height effect.
    Transfer to a common reference before interpreting their contrasts.
    """

    revision_id: UUID
    reference_height: u.Quantity | None
    drops: GABLLevel
    series: GABLLevel
    sessions: GABLLevel
    bearings: GABLLevel
    _membership: pd.DataFrame = field(repr=False)
    repeatability_assigned: bool = False

    def session_effects(self) -> SessionEffects:
        """Compare sessions and opposite bearings at the reporting height.

        Returns
        -------
        SessionEffects
            Session offsets and signed differences in µGal. Repeated
            bearings at distinct weighted UTC epochs can identify a
            common slope in µGal/h. See `trend_status` if it is absent.

        Raises
        ------
        ValueError
            If the revision has no common reporting height.

        Notes
        -----
        Use generalized least squares on an independent set of session
        contrasts with their full covariance. No residual rescaling is
        applied. This assumes one linear time dependence across bearings.
        Singular contrast covariance withholds a rate. This diagnostic
        does not solve exact constraints in a singular model.
        Civil timestamps omit leap seconds. A fitted trend can reflect
        environmental or session changes. It does not establish instrument
        drift or apply a correction. Check for extrapolation and residual
        disagreement even if a rate can be estimated.

        Examples
        --------
        .. code-block:: python

            from gmeterpy.meters.gabl import GABLRevision

            effects = GABLRevision.load("visit.gabl").diagnostics().session_effects()
            print(effects.trend_status, effects.table)
        """
        return session_effects(self)

    def drop_repeatability(self) -> DropRepeatability:
        """Estimate unexplained drop variance within each physical series.

        Returns
        -------
        DropRepeatability
            Observed and predicted sample variances, signed excess and
            the projected contribution of independent excess errors.
            Values are conditional on the recorded selection and weights.

        Raises
        ------
        ValueError
            If a contributing series has fewer than two accepted drops
            or a within-series contrast has unresolved uncertainty, or
            repeatability is already assigned.

        Notes
        -----
        Assume constant underlying gravity within each series. With
        covariance C for n accepted drops, the expected sample variance
        is (trace(C) − sum(C)/n)/(n − 1). Subtract this from observed
        scatter before proposing additional noise. A shared offset
        cancels even if its magnitude is unknown. The historical
        statistical error stays separate. Clipping can suppress observed
        scatter. This calculation holds the mask and weights fixed and
        does not correct for selection or estimate the uncertainty of
        the fitted variances.

        Examples
        --------
        .. code-block:: python

            from gmeterpy.meters.gabl import GABLRevision

            review = GABLRevision.load("visit.gabl").diagnostics()
            print(review.drop_repeatability().pooled)
        """
        if self.repeatability_assigned:
            raise ValueError("Repeatability already assigned. Use the physical budget.")
        return drop_repeatability(self)

    @property
    def membership(self) -> pd.DataFrame:
        """Return a detached copy of contributions, including excluded drops."""
        return self._membership.copy()


def _project(gravity, groups, normalized):
    """Apply normalized weights, preserving constant signed responses exactly."""
    sizes = np.array([len(ix) for ix in groups])
    projection = sparse.csr_matrix(
        (np.concatenate(normalized), np.concatenate(groups), np.r_[0, sizes.cumsum()]),
        shape=(len(groups), sizes.sum()),
    )
    values = gravity.nominal.value
    first = np.array([ix[0] for ix in groups])
    # Center before averaging to retain small differences in large gravity values.
    offsets = values[first]
    centers = np.empty_like(values)
    centers[projection.indices] = np.repeat(offsets, sizes)
    means = offsets + projection @ (values - centers)
    effects = {}
    for source, matrix in gravity.responses.items():
        projected = (projection @ matrix).tolil()
        # A shared unknown must cancel exactly between unequal groups.
        # Preserve the direct product for all varying response columns.
        for i, ix in enumerate(groups):
            if len(ix) == 1:
                continue
            columns = matrix.getrow(ix[0]).indices
            if not len(columns):
                continue
            block = matrix[ix][:, columns].tocsc()
            block.sum_duplicates()
            for col in np.flatnonzero(np.diff(block.indptr) == len(ix)):
                start, end = block.indptr[col : col + 2]
                entries = block.data[start:end]
                if np.all(entries == entries[0]):
                    projected[i, columns[col]] = entries[0]
        effects[source] = projected.tocsr()
    return Quantity.from_responses(means * u.uGal, effects)


def _aggregate(drops, all_rows, keys):
    rows = drops._rows
    counts = all_rows.groupby(keys, sort=False, observed=True).size()
    index = rows.groupby(keys, sort=False, observed=True).indices
    groups, weights, records = [], [], []
    for label, ix in sorted(index.items(), key=lambda item: item[1][0]):
        group = rows.iloc[ix]
        weight = group.weight.to_numpy()
        total = weight.sum()
        if total <= 0:
            raise ValueError(f"No positive occupation weight for {label!r}")
        normalized = weight / total
        start = group.epoch.min()
        seconds = (group.epoch - start).dt.total_seconds().to_numpy()
        epoch = start + pd.Timedelta(
            round(float(seconds @ normalized) * 1e9), unit="ns"
        )
        groups.append(ix)
        weights.append(normalized)
        records.append(
            dict(
                id=label,
                bearing=group.bearing.iloc[0],
                epoch=epoch,
                recorded=counts.at[label],
                accepted=len(ix),
                weight=total,
                drop_ids=tuple(group.id),
            )
        )

    gravity = _project(drops.gravity, groups, weights)
    table = pd.DataFrame(records)
    table["gravity_ugal"] = gravity.nominal.value
    return GABLLevel(gravity, table)


def diagnostics(revision):
    """Read the stored solution without invoking any reduction methods."""
    estimate = revision.estimate()
    membership = revision.drop_contributions
    rows = membership[
        ["id", "seance", "series", "azimuth", "time", "weight", "accepted", "g_result"]
    ].rename(
        columns={
            "seance": "session",
            "azimuth": "bearing",
            "time": "epoch",
            "g_result": "gravity_ugal",
        }
    )
    if rows[["session", "series", "bearing", "epoch"]].isna().any().any():
        raise ValueError("Missing session, series, bearing or epoch")
    rows["bearing"] = rows.bearing.astype(str).str.strip().str.lower()
    if (rows.groupby("session", observed=True).bearing.nunique() > 1).any():
        raise ValueError("Expected one bearing per GABL session")
    rows["epoch"] = pd.to_datetime(rows.epoch, utc=True)
    active = rows.loc[rows.accepted].reset_index(drop=True)
    if (
        tuple(rows.id) != estimate.input_ids
        or tuple(active.id) != estimate.drop_ids
        or tuple(rows.weight) != estimate.weights
    ):
        raise ValueError("Inconsistent GABL drop IDs or weights")
    active["drop_ids"] = [(key,) for key in active.id]
    active["recorded"] = active["accepted"] = 1
    drops = GABLLevel(estimate.drop_gravity, active)
    return GABLDiagnostics(
        revision.record.id,
        estimate.reference_height,
        drops,
        _aggregate(drops, rows, ["session", "series"]),
        _aggregate(drops, rows, "session"),
        _aggregate(drops, rows, "bearing"),
        membership,
        revision._inputs is not None and revision._inputs.repeatability is not None,
    )
