"""Independent GABL reductions with a shared history."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import pandas as pd
from thegeodesy import u

from gmeterpy.meters.gabl import _repeatability
from gmeterpy.meters.gabl.calibration import CalibrationSchedule
from gmeterpy.meters.gabl.diagnostics import GABLDiagnostics, diagnostics
from gmeterpy.meters.gabl.identity import GABLAcquisition
from gmeterpy.meters.gabl.repeatability import DropRepeatability, SeriesRepeatability
from gmeterpy.meters.gabl.replay import GABLReplay, replay
from gmeterpy.meters.gabl.uncertainty import GABLEstimate, UncertaintyInputs

if TYPE_CHECKING:
    from thegeodesy.metrology import SourceRegistry

    from gmeterpy.meters.gabl.core import GABLProject


@dataclass(frozen=True, slots=True)
class RevisionRecord:
    """Summary of one reduction and its changes from the parent.

    Gravity is positive downwards in µGal. The optional reference height
    is in metres above the declared local datum. The accepted count
    includes reinstatements. The two ID tuples describe actual membership
    changes, including those from repeated screening. Both are empty
    for the initial reduction.
    """

    id: UUID
    parent_id: UUID | None
    operation: str
    reason: str
    gravity_ugal: float
    reference_height_m: float | None
    accepted: int
    added: tuple
    removed: tuple


@dataclass(frozen=True, slots=True, eq=False)
class GABLRevision:
    """Immutable snapshot of a GABL reduction, created by `GABLProject.snapshot`.

    Attributes
    ----------
    record : RevisionRecord
        Identity, reason and outcome of this reduction.
    parent : GABLRevision or None
        Earlier reduction used to create this one. An initial snapshot
        has no parent. Branches can share an immutable parent.

    Notes
    -----
    The snapshot owns its working data, evaluated results and uncertainty
    inputs. Obtain a detached working copy through `project`. Reading the
    history or a result never runs a correction provider. A new revision
    that updates model inputs may call dependent providers. Custom providers
    are responsible for their own external state.
    """

    record: RevisionRecord
    parent: GABLRevision | None = field(repr=False)
    _project: GABLProject = field(repr=False)
    _inputs: UncertaintyInputs | None = field(repr=False)
    _estimate: GABLEstimate | None = field(repr=False)
    _review: pd.DataFrame | None = field(default=None, repr=False)
    _contributions: pd.DataFrame | None = field(default=None, repr=False)

    @classmethod
    def _capture(cls, project, inputs, operation, reason, parent=None):
        """Take ownership of an independent project only after validation."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Give a nonempty reason for the revision")
        _repeatability.validate_step(parent, inputs, operation)

        rows = project.drop_review
        selected = tuple(rows.id[rows.accepted])
        added = removed = ()
        if parent is not None:
            before = parent.drop_review
            previous = tuple(before.id[before.accepted])
            old, new = set(previous), set(selected)
            added = tuple(key for key in selected if key not in old)
            removed = tuple(key for key in previous if key not in new)

        inputs = deepcopy(inputs)
        result = None
        if inputs is not None or (project._drops and project._fit_gradient == 0):
            result = project.estimate(inputs)
        height = project.reference_height
        record = RevisionRecord(
            uuid4(),
            None if parent is None else parent.record.id,
            operation,
            reason.strip(),
            float(project.gravity.m_as(u.uGal)),
            None if height is None else float(height.m_as(u.m)),
            len(selected),
            added,
            removed,
        )
        return cls(
            record, parent, project, inputs, result, rows, project.drop_contributions
        )

    def save(self, path, *, overwrite: bool = False) -> None:
        """Save this fitted reduction and its ancestors for continued work.

        Parameters
        ----------
        path : str or path-like
            Standalone GABL revision file in an existing directory.
            It contains the full path from the initial reduction to
            this revision, including selections, reasons, pressure
            readings, calibration sources and conditional estimates.
        overwrite : bool, optional
            Replace the destination after a successful write, False by
            default. Save sibling trials to separate files.

        Raises
        ------
        RuntimeError
            If this is a table-only reduction without fitted trajectories.
        TypeError, ValueError
            For unsupported metadata or inconsistent fitted records.
        FileExistsError, OSError
            If the file exists without permission to replace it or
            writing fails.

        Notes
        -----
        The file preserves the retained crossing windows and evaluated
        corrections. Custom provider code stays outside the archive.
        A change requiring an unavailable provider raises ValueError.
        Check permissions before sharing observations or station metadata.
        """
        from ._resume import save_revision

        save_revision(self, path, overwrite)

    @classmethod
    def load(cls, path, *, sources: SourceRegistry | None = None) -> GABLRevision:
        """Reopen a revision and its history without repeating the reduction.

        Parameters
        ----------
        path : str or path-like
            Revision file written by `save`. Use files from trusted sources.
        sources : SourceRegistry, optional
            Share a registry across files for early detection of conflicting
            uncertainty definitions. By default validate this file alone.

        Returns
        -------
        GABLRevision
            Saved reduction with the original revision and observation
            identities. Inspect stored results, compare independently
            loaded trials or make another child. The retained fit exposes
            coefficients, residuals, standard errors, covariance and
            robust diagnostics without a live regression solver.

        Raises
        ------
        OSError
            If the file cannot be read.
        TypeError, ValueError
            For damaged or incompatible files, invalid history or
            inconsistent source definitions.
        """
        from ._resume import load_revision

        return load_revision(path, sources)

    @property
    def tide_system(self) -> str | None:
        """Permanent tide convention declared by the active Earth tide correction.

        None indicates that no convention was recorded. This reads only
        the stored metadata of ``c_tide`` and never runs the predictor.
        """
        if "c_tide" not in self._project.corrections:
            return None
        metadata = self._project._column_meta.get("c_tide") or {}
        return metadata.get("tide_system")

    @property
    def acquisition(self) -> GABLAcquisition:
        """Original observations of this revision, including rejected drops."""
        return self._project.acquisition

    @property
    def history(self) -> tuple[RevisionRecord, ...]:
        """Records from the root to this revision, excluding sibling trials."""
        records = []
        current = self
        while current is not None:
            records.append(current.record)
            current = current.parent
        return tuple(reversed(records))

    @property
    def decision_history(self) -> pd.DataFrame:
        """Return all explicit edits in application order, including reversals.

        Each row gives the revision ID, original drop ID, resulting
        acceptance and operator reason. Earlier edits already present on
        the initial project are attributed to the initial snapshot.
        Automatic changes are recorded in `history` and `drop_review`.
        """
        batches = []
        current = self
        while current is not None:
            parent = current.parent
            start = 0 if parent is None else len(parent._project._reviews)
            batches.append((current.record.id, current._project._reviews[start:]))
            current = parent
        return pd.DataFrame(
            [
                (revision, edit.key, edit.accepted, edit.reason)
                for revision, edits in reversed(batches)
                for edit in edits
            ],
            columns=["revision_id", "id", "accepted", "reason"],
        )

    @property
    def project(self) -> GABLProject:
        """Independent working copy for inspecting fits or trying other edits."""
        return self._project.copy()

    @property
    def inputs(self) -> UncertaintyInputs:
        """Detached uncertainty settings, excluding errors bound to revised readings."""
        return (
            deepcopy(self._inputs) if self._inputs is not None else UncertaintyInputs()
        )

    @property
    def gravity(self):
        """Recorded downward occupation gravity in µGal."""
        return self.record.gravity_ugal * u.uGal

    @property
    def drop_review(self) -> pd.DataFrame:
        """Detached original and effective drop decisions with weights."""
        if self._review is None:
            return self._project.drop_review
        return self._review.copy()

    @property
    def gravity_terms(self) -> tuple[str, ...]:
        """Signed correction columns in application order, including any transfer."""
        return tuple(self._project._gravity_terms())

    @property
    def drop_contributions(self) -> pd.DataFrame:
        """Recorded signed contributions in µGal, including zeroes for exclusions.

        The returned table is detached. Each row preserves the original
        drop ID, UTC time, dimensionless weight, signed corrections and
        contribution to the downward occupation gravity at the reporting
        height. See `GABLProject.drop_contributions` for the weighting rules.
        """
        if self._contributions is None:
            return self._project.drop_contributions
        return self._contributions.copy()

    def diagnostics(self) -> GABLDiagnostics:
        """Inspect drop, series, session and bearing estimates without refitting.

        Returns
        -------
        GABLDiagnostics
            Detached quantities and membership at the recorded heights.
            Within each group, weights are the original drop weights
            divided by their sum. See `GABLLevel` for units and ordering.

        Raises
        ------
        RuntimeError
            If no fitted estimate was recorded.
        ValueError
            For missing grouping information, multiple bearings within
            a session or a contributing group without positive weight.

        Examples
        --------
        Inspect an archived revision with its original uncertainty sources.

        .. code-block:: python

            from gmeterpy.meters.gabl import GABLRevision

            review = GABLRevision.load("visit.gabl").diagnostics()
            print(review.sessions.table)
            print(review.sessions.covariance(known_only=True))
        """
        return diagnostics(self)

    def estimate(self) -> GABLEstimate:
        """Return a detached copy of the conditional estimate and its budget.

        Raises
        ------
        RuntimeError
            If the snapshot contains only a nominal reduction, for example
            a reviewed table without trajectories or a nonzero-gradient fit.
        """
        if self._estimate is None:
            raise RuntimeError("This revision has no zero-gradient trajectory fits")
        return deepcopy(self._estimate)

    def replay(self) -> GABLReplay:
        """Check this reduction offline without changing its history.

        Returns
        -------
        GABLReplay
            Recalculated project, optional estimate and the names of any
            outputs that differ. Check `matches` for exact agreement.
            A difference leaves the saved result available for inspection.

        Raises
        ------
        ValueError, RuntimeError
            If the saved inputs can no longer be reduced, for example
            because a manual decision conflicts with automatic screening.

        Notes
        -----
        Replay starts with fitted downward gravity and the signed correction
        columns in µGal. It repeats external pressure alignment at drop
        epochs, correction summation, screening, manual decisions, height
        transfer, averaging and conditional uncertainty propagation. It
        uses the recorded selection rules and calibration inputs. It never
        reads native files, fits trajectories or calls correction providers.
        Agreement checks reproducibility from those inputs. It cannot
        establish the validity of a model or its calibration.

        Examples
        --------
        Check an existing revision before comparing it with another one.

        .. code-block:: python

            result = GABLRevision.load("morning.gabl").replay()
            if not result.matches:
                print(result.differences)
        """
        return replay(self)

    def _child(self, project, inputs, operation, reason):
        return self._capture(project, inputs, operation, reason, parent=self)

    @property
    def calibration_assignments(self) -> pd.DataFrame:
        """Detached per-drop certificate trace, including excluded drops.

        Times and validity bounds are in UTC. Compare this table with
        the parent's to inspect a calibration revision. As in `estimate`,
        a nominal-only snapshot raises RuntimeError.
        """
        if self._estimate is None:
            raise RuntimeError("This revision has no zero-gradient trajectory fits")
        return self._estimate.calibration_assignments

    def assign_calibrations(
        self,
        *schedules: CalibrationSchedule,
        reason: str,
        replace_existing: bool = False,
    ) -> GABLRevision:
        """Return a child assessed with dated calibration uncertainties.

        Parameters
        ----------
        *schedules : CalibrationSchedule
            One complete schedule per changed input. Supply both vacuum
            inputs together if neither was previously assessed. Each
            schedule must cover all drop epochs, including exclusions.
        reason : str
            Nonblank reason for the assignment or revision.
        replace_existing : bool, optional
            Allow replacement of existing input errors or schedules.
            Defaults to False. A revised schedule must describe the same
            instrument and configuration.

        Returns
        -------
        GABLRevision
            A new assessment with unchanged fits, weights and nominal
            gravity. Unchanged inputs retain their uncertainty sources.

        Raises
        ------
        TypeError, ValueError
            For invalid, missing, duplicate, conflicting or incomplete
            schedules. Include errors of revised pressure inputs in
            `revise_pressure` itself.
        RuntimeError
            If the occupation does not have fitted trajectories.

        Notes
        -----
        To correlate two issues of a certificate, use the same quantity
        for their shared reference error and add any independent terms
        separately. The resulting covariance is included by `compare`.
        """
        if not schedules:
            raise ValueError("Supply at least one calibration schedule")
        if not isinstance(replace_existing, bool):
            raise TypeError("replace_existing must be a boolean")
        inputs = self.inputs
        changes = {}
        for schedule in schedules:
            if not isinstance(schedule, CalibrationSchedule):
                raise TypeError("Expected a CalibrationSchedule")
            name = schedule.parameter
            if name in changes:
                raise ValueError(f"Duplicate calibration schedule for {name}")
            current = getattr(inputs, name)
            if current is not None and not replace_existing:
                raise ValueError(f"Use replace_existing=True to replace {name}")
            if isinstance(current, CalibrationSchedule) and (
                current.instrument != schedule.instrument
                or current.configuration != schedule.configuration
            ):
                raise ValueError(f"Changed instrument or configuration for {name}")
            changes[name] = schedule

        return self._child(
            self._project, replace(inputs, **changes), "calibration", reason
        )

    def revise_screening(self, *, reject=(), reinstate=(), reason: str) -> GABLRevision:
        """Return a child after manual changes to the current selection.

        Parameters
        ----------
        reject, reinstate : tuple or iterable of tuple, optional
            Original drop IDs, empty by default. Each must change status.
        reason : str
            Nonblank explanation retained with every changed drop.

        Returns
        -------
        GABLRevision
            Reviewed reduction with recomputed weights and uncertainty.
            `GABLProject.revise_screening` validates the selection before
            the child is created.
        """
        project = self._project.revise_screening(
            reject=reject, reinstate=reinstate, reason=reason
        )
        return self._child(project, self._inputs, "review", reason)

    def reprocess(
        self, *, reason: str, sigma=None, reject_by=None, mean_by=None
    ) -> GABLRevision:
        """Return a child after repeating automatic screening and manual decisions.

        Parameters
        ----------
        reason : str
            Nonblank reason for the new reduction.
        sigma : float, optional
            Positive clipping limit in population standard deviations.
        reject_by, mean_by : {"series", "seance", "azimuth"}, optional
            Screening and averaging groups. Omitted settings are inherited.

        Returns
        -------
        GABLRevision
            Reduction with the new settings. A conflicting manual decision
            or invalid group raises ValueError as in `GABLProject.reprocess`.
        """
        project = self.project.reprocess(
            sigma=sigma, reject_by=reject_by, mean_by=mean_by
        )
        return self._child(project, self._inputs, "reprocess", reason)

    def revise_pressure(
        self,
        pressure=None,
        *,
        baro_factor=None,
        drop_ids=None,
        max_gap=None,
        reason: str,
    ) -> GABLRevision:
        """Return a child with new pressure readings or barometric coefficient.

        Parameters
        ----------
        pressure, baro_factor : pint.Quantity, Measurement or thegeodesy.metrology.Quantity, optional
            Absolute positive pressure and signed acceleration per pressure.
            Supply at least one. Replacements carry their own uncertainty
            and supersede the corresponding input error. Pint quantities
            and ``gmeterpy.models.Measurement`` values are treated as exact.
            Omitted inputs preserve their existing sources.
        drop_ids : sequence of tuple, optional
            Vector input order, defaulting to this revision's drop order.
        max_gap : pint.Quantity, optional
            Pass ``pressure`` as an external PressureSeries and give a
            positive maximum gap for interpolation at the drop epochs.
            In that case omit ``drop_ids``.
        reason : str
            Nonblank explanation of the change.

        Returns
        -------
        GABLRevision
            Reprocessed reduction following `GABLProject.revise_pressure`.
        """
        project = self._project.revise_pressure(
            pressure, baro_factor=baro_factor, drop_ids=drop_ids, max_gap=max_gap
        )
        inputs = self._inputs
        if inputs is not None:
            if pressure is not None:
                inputs = replace(inputs, barometer=None)
            if baro_factor is not None:
                inputs = replace(inputs, baro_factor=None)
        return self._child(project, inputs, "pressure", reason)

    def transfer(
        self,
        *,
        height,
        reason: str,
        profile=None,
        height_datum=None,
        allow_extrapolation=False,
        inputs=None,
    ) -> GABLRevision:
        """Return a child transferred to a local reporting height.

        Parameters
        ----------
        height : pint.Quantity
            Target height above the local datum, positive upwards.
        reason : str
            Nonblank reason for transferring gravity.
        profile, height_datum, allow_extrapolation : optional
            Profile, common datum and coverage option of `GABLProject.transfer`.
            Retargeting reuses the profile and datum by default.
        inputs : UncertaintyInputs, optional
            Complete replacement settings. By default retain setup and
            calibration sources. A different profile requires a new assessment
            of its coefficients. A changed target is treated as fixed unless
            its uncertainty is explicitly supplied here.

        Returns
        -------
        GABLRevision
            Transferred reduction retaining this revision's drop review.
        """
        project = self._project.transfer(
            height=height,
            profile=profile,
            height_datum=height_datum,
            allow_extrapolation=allow_extrapolation,
        )
        if inputs is None and self._inputs is not None:
            inputs = self._inputs
            old = self._project.height_profile
            if old is None or project.height_profile._source_id != old._source_id:
                inputs = replace(inputs, profile_errors=None)
            if self._project.reference_height != project.reference_height:
                inputs = replace(inputs, target_error=None)
        return self._child(project, inputs, "transfer", reason)

    def with_repeatability(
        self, result: DropRepeatability | SeriesRepeatability, *, reason: str
    ) -> GABLRevision:
        """Apply an explicit empirical uncertainty scenario to this revision.

        Parameters
        ----------
        result : DropRepeatability or SeriesRepeatability
            Estimate from this exact revision. Supply a drop result for
            independent additional errors per drop. A pooled series result
            includes those errors and an independent offset per series.
        reason : str
            Nonblank explanation of the selected model and its assumptions.

        Returns
        -------
        GABLRevision
            Child with the same nominal gravity, statistical error,
            screening and weights. The new sources propagate from accepted
            drops into group and occupation covariance.

        Raises
        ------
        TypeError, ValueError
            If the estimate is invalid, stale, already applied or belongs
            to a different revision.

        Notes
        -----
        The inferred variances are fixed in subsequent revisions, including
        screening changes. To re-estimate, start from the parent without
        these components and repeat the analysis on the new selection.
        Reinstate a completely unassessed series on that parent first.
        Check for overlap with externally supplied error terms. Variance
        estimation uncertainty is excluded. Comparing alternative scales
        on the same fits assumes the same underlying standardized drop
        and series errors. The scales change their signed responses.

        Examples
        --------
        .. code-block:: python

            from gmeterpy.meters.gabl import GABLRevision

            rev = GABLRevision.load("visit.gabl")
            noise = rev.diagnostics().drop_repeatability()
            trial = rev.with_repeatability(noise, reason="Independent drop noise")
        """
        inputs = self.inputs
        if inputs.repeatability is not None:
            raise ValueError("Repeatability already assigned")
        model = _repeatability.assign(self, result)
        return self._child(
            self._project, replace(inputs, repeatability=model), "repeatability", reason
        )

    def with_uncertainties(
        self, inputs: UncertaintyInputs, *, reason: str
    ) -> GABLRevision:
        """Return a child with revised uncertainty inputs and unchanged nominal data.

        Parameters
        ----------
        inputs : UncertaintyInputs
            Complete settings. Reuse common quantities across revisions
            to retain covariance. Preserve `inputs.repeatability` to
            continue with fixed empirical variances or set it to None
            to remove them. Assign new scales with `with_repeatability`.
        reason : str
            Nonblank explanation for the assessment.

        Returns
        -------
        GABLRevision
            New budget for the same fits, screening and weights. Invalid
            inputs raise the same exceptions as `GABLProject.estimate`.
        """
        if not isinstance(inputs, UncertaintyInputs):
            raise TypeError("Expected UncertaintyInputs")
        return self._child(self._project, inputs, "uncertainty", reason)
