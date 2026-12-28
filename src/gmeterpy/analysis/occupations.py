"""Absolute gravity observations at a declared point and reporting height."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from thegeodesy import u
from thegeodesy.conventions import tide_system as normalize_tide_system
from thegeodesy.metrology import Quantity, SourceRegistry

from gmeterpy.survey.instruments import InstrumentHistory, _epoch

from .consistency import OccupationConsistency, consistency
from .differences import (
    OccupationDifferences,
    _check_pair,
    _directed_differences,
    _GravitySeries,
    _source_table,
)

if TYPE_CHECKING:
    from gmeterpy.meters.gabl import GABLRevision


def _label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty {name}")
    return value.strip()


def _registry(sources):
    if sources is None:
        return SourceRegistry()
    if not isinstance(sources, SourceRegistry):
        raise TypeError("Expected a SourceRegistry")
    return sources


def _same_height(heights):
    # Bound unit conversion roundoff symmetrically across the whole set.
    values = [height.m_as(u.m) for height in heights]
    return np.isclose(min(values), max(values), rtol=4 * np.finfo(float).eps, atol=0)


def _scalar(value, unit, name):
    if not isinstance(value, u.Quantity) or value.ndim != 0:
        raise TypeError(f"Supply scalar {name} with physical units")
    if np.ma.is_masked(value.magnitude) or not np.isrealobj(value.magnitude):
        raise ValueError(f"Expected a real, unmasked {name}")
    result = value.to(unit).copy()
    if not np.isfinite(result.magnitude):
        raise ValueError(f"Expected finite {name}")
    result.magnitude.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AbsoluteOccupation:
    """One observed value of downward gravity at a specified point and height.

    Supply an independently reduced value directly or call `from_gabl`
    for a completed GABL revision. All labels are explicit declarations
    by the caller. Check them against the original survey records.

    Parameters
    ----------
    station, point : str
        Station and physical mark at that station.
    instrument : str
        Instrument identifier for this visit. Matching names do not
        establish shared uncertainty.
    start, end : datetime or str
        First and last observation epochs, inclusive. Supply datetimes
        or ISO calendar dates with optional hours and minutes, seconds
        to nanosecond precision and UTC offset (Z or ±hh:mm). Naive
        epochs are UTC. A single epoch is allowed.
    height : pint.Quantity
        Scalar reporting height, positive upwards relative to `height_datum`.
        Stored in metres. Include any height error in `gravity`.
    height_datum : str
        Local origin of the reporting height.
    tide_system, correction_basis : str
        Permanent tide convention and an identifier for the physical
        corrections included in the reported gravity. No correction is
        applied by constructing the observation.
    gravity : thegeodesy.metrology.Quantity or pint.Quantity
        Scalar gravity with its signed uncertainty sources, stored in µGal.
        A Pint value here is an observation of unknown uncertainty.
        Use `Quantity.exact` to explicitly condition on a known value.
    acquisition_id : str
        Stable identifier of the original recordings. Keep the same ID
        for revised submissions from the same observations.
    reference : str
        Source report, submission or revision identifier.
    statistical_error : pint.Quantity, optional
        Nonnegative scatter-based standard error, stored separately in
        µGal. It is never automatically added to the uncertainty budget.
    observation_ids : sequence of str, optional
        Original observation identifiers, including rejected observations
        where available. Omit for a summary with no drop-level provenance.

    Raises
    ------
    TypeError, ValueError
        For missing declarations, invalid dimensions or units, nonfinite
        values, negative standard error or reversed observation interval.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.metrology import Quantity
    >>> from gmeterpy.analysis import AbsoluteOccupation
    >>> reading = AbsoluteOccupation(
    ...     station="A", point="bolt", instrument="meter 1",
    ...     start="2025-01-01T10:00", end="2025-01-01T11:00",
    ...     height=130*u.cm, height_datum="mark", tide_system="zero tide",
    ...     correction_basis="survey 1", gravity=Quantity(981000000*u.uGal, uncertainty=2),
    ...     acquisition_id="A-day1", reference="report 1")
    >>> float(reading.height.magnitude), float(reading.gravity.uncertainty.std.magnitude)
    (1.3, 2.0)
    """

    station: str
    point: str
    instrument: str
    start: datetime | str
    end: datetime | str
    height: u.Quantity
    height_datum: str
    tide_system: str
    correction_basis: str
    gravity: Quantity | u.Quantity
    acquisition_id: str
    reference: str
    statistical_error: u.Quantity | None = None
    observation_ids: tuple[str, ...] = field(default=(), repr=False)
    revision: GABLRevision | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        for name in (
            "station",
            "point",
            "instrument",
            "height_datum",
            "tide_system",
            "correction_basis",
            "acquisition_id",
            "reference",
        ):
            object.__setattr__(self, name, _label(getattr(self, name), name))
        if isinstance(self.observation_ids, str):
            raise TypeError("Supply observation_ids as a sequence of identifiers")
        ids = tuple(_label(i, "observation ID") for i in self.observation_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate observation ID within one occupation")
        object.__setattr__(self, "observation_ids", ids)
        object.__setattr__(self, "tide_system", normalize_tide_system(self.tide_system))

        start, end = _epoch(self.start), _epoch(self.end)
        if start > end:
            raise ValueError("Occupation end precedes its start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "height", _scalar(self.height, u.m, "height"))

        gravity = self.gravity
        if not isinstance(gravity, Quantity):
            gravity = Quantity(
                _scalar(gravity, u.uGal, "gravity"), name="reported gravity"
            )
        if gravity.nominal.ndim != 0:
            raise ValueError("Expected scalar occupation gravity")
        object.__setattr__(self, "gravity", gravity.to(u.uGal))

        if self.statistical_error is not None:
            error = _scalar(self.statistical_error, u.uGal, "statistical_error")
            if error.magnitude < 0:
                raise ValueError("Expected nonnegative statistical_error")
            object.__setattr__(self, "statistical_error", error)

    @classmethod
    def from_gabl(
        cls,
        revision: GABLRevision,
        *,
        point: str,
        instrument: str,
        tide_system: str,
        correction_basis: str,
    ) -> AbsoluteOccupation:
        """Use a fitted GABL revision at its transferred reporting height.

        Parameters
        ----------
        revision : GABLRevision
            Saved or in-memory reduction with observation provenance and a
            conditional estimate. Use `project.snapshot(inputs)` for a
            completed project. Transfer to a declared height first.
        point, instrument, tide_system, correction_basis : str
            Physical mark, meter identity, permanent tide convention and
            correction basis verified against the field record.

        Returns
        -------
        AbsoluteOccupation
            Downward gravity in µGal with original source identities and
            the full UTC interval including excluded drops. The `revision`
            attribute gives access to the fits and review history.

        Raises
        ------
        TypeError, ValueError, RuntimeError
            If the supplied result lacks provenance, an estimate, a
            reporting height, station, datum or a required declaration.

        Notes
        -----
        A normalized mean preserves a constant error exactly. For each
        source column identical across all accepted drops the comparison
        uses that common response directly, avoiding floating-point
        residuals when a shared unknown cancels. Other columns retain
        their evaluated responses. The stored revision stays unchanged.
        """
        from gmeterpy.meters.gabl import GABLRevision

        if not isinstance(revision, GABLRevision):
            raise TypeError("Expected a GABLRevision")
        acquisition = revision.acquisition
        key = acquisition.id
        if key is None:
            raise ValueError("Incomplete GABL observation provenance")
        recorded = revision.tide_system
        if recorded is not None and normalize_tide_system(
            recorded
        ) != normalize_tide_system(tide_system):
            raise ValueError("Tide system conflicts with the recorded GABL correction")
        estimate = revision.estimate()
        if estimate.reference_height is None:
            raise ValueError("Transfer the GABL occupation to a reporting height first")
        epochs = revision.drop_review.time
        if epochs.isna().any():
            raise ValueError("Missing GABL observation epoch")

        result = cls(
            station=estimate.station,
            point=point,
            instrument=instrument,
            start=epochs.min(),
            end=epochs.max(),
            height=estimate.reference_height,
            height_datum=estimate.height_datum,
            tide_system=tide_system,
            correction_basis=correction_basis,
            gravity=_comparison_gravity(estimate),
            statistical_error=estimate.statistical_error,
            acquisition_id=key,
            observation_ids=acquisition.observation_ids,
            reference=str(revision.record.id),
        )
        object.__setattr__(result, "revision", revision)
        return result

    def instrument_configuration(self, history):
        """Check a fitted GABL visit against its physical instrument log.

        Parameters
        ----------
        history : gmeterpy.survey.InstrumentHistory
            Log with the persistent ID supplied when forming the visit.
            The log supplies the serial independently of the drop files.

        Returns
        -------
        gmeterpy.survey.InstrumentConfiguration
            Entry covering the complete occupation, including rejected
            drops. Each applied certificate must be approved explicitly.

        Raises
        ------
        ValueError
            For absent fit evidence, a different instrument, a change
            during observation or an unapproved component calibration.
        """
        if self.revision is None:
            raise ValueError("A fitted GABL revision is required")
        if (
            not isinstance(history, InstrumentHistory)
            or history.model != "GABL"
            or history.id != self.instrument
        ):
            raise ValueError("Expected the GABL instrument named by the occupation")
        config = history.at(self.start, self.end)
        for row in self.revision.calibration_assignments.itertuples():
            config._require(row.parameter, row.instrument, row)
        return config

    def locate(self, mark, *, epoch=None, height=None):
        """Locate the reported gravity above a dated physical mark.

        Parameters
        ----------
        mark : gmeterpy.survey.SurveyMark
            Matching station, point and local height datum. Its ellipsoid
            normal must be the vertical used for the reported height.
        epoch : thegeodesy.referencing.Epoch, optional
            Representative UTC instant within the inclusive visit. Defaults
            to the midpoint in elapsed SI time, rounded down to nanoseconds.
        height : thegeodesy.metrology.Quantity, optional
            Measured reporting height with the same nominal value. Defaults
            to the fixed declared level. Reuse sources already present in
            gravity for a shared height error.

        Returns
        -------
        gmeterpy.survey.SurveyLocation
            Dated reporting point. Gravity and corrections remain unchanged.

        Raises
        ------
        ValueError
            For inconsistent labels or heights, an invalid representative
            epoch or a visit spanning a gap or change of station solution.
        """
        from gmeterpy.survey.marks import SurveyMark, _utc

        if not isinstance(mark, SurveyMark) or (
            mark.station,
            mark.point,
            mark.height_datum,
        ) != (self.station, self.point, self.height_datum):
            raise ValueError("Check station, point and height datum")
        if height is None:
            height = self.height
        elif (
            not isinstance(height, Quantity)
            or height.nominal.ndim
            or not _same_height([height.nominal, self.height])
        ):
            raise ValueError("Use the declared reporting height")
        return mark._visit(_utc(self.start), _utc(self.end), height, epoch)

    def save(self, path, *, overwrite: bool = False) -> None:
        """Save this visit independently for later comparison.

        Parameters
        ----------
        path : str or path-like
            Destination in an existing directory. A fitted visit includes
            the revision and its ancestors. A supplied report contains
            only its declared data and uncertainty sources.
        overwrite : bool, optional
            Replace an existing file atomically after a successful write.
            The default protects any existing file.

        Raises
        ------
        FileExistsError, OSError
            If a file cannot be created or replaced.
        ValueError, TypeError
            If the data cannot be represented in the archive.

        Notes
        -----
        Use one file per visit. The file includes identifying metadata
        and can contain original observations. Check permission to share it.
        Use `AbsoluteOccupation.load` to read this file.
        """
        from gmeterpy.io._absolute import save_occupation

        save_occupation(self, path, overwrite)

    @classmethod
    def load(cls, path, *, sources: SourceRegistry | None = None) -> AbsoluteOccupation:
        """Reopen one absolute occupation without fitting or prediction.

        Parameters
        ----------
        path : str or path-like
            Trusted file created by `AbsoluteOccupation.save`.
        sources : SourceRegistry, optional
            Check shared definitions against previously opened files.
            If omitted, check this file independently.

        Returns
        -------
        AbsoluteOccupation
            Original observation with signed source identities and, for
            a fitted GABL visit, its reviewable revision history.

        Raises
        ------
        OSError, TypeError, ValueError
            If the archive is unreadable or incompatible, the registry
            is invalid or a source definition conflicts.
        """
        from gmeterpy.io._absolute import load_occupation

        with _registry(sources).transaction() as staged:
            return load_occupation(path, staged)


def _comparison_gravity(estimate):
    """A normalized mean transmits a constant error with exactly unit gain."""
    effects = estimate.gravity.responses
    for source, response in estimate.drop_gravity.responses.items():
        # Keep the archived projection of every varying column. A tiny
        # residual on an unknown input must never be rounded away.
        n = response.shape[0]
        if response.nnz < n:
            continue
        columns = response.tocsc()
        columns.sum_duplicates()
        full = np.flatnonzero(np.diff(columns.indptr) == n)
        for index in full:
            start, stop = columns.indptr[index : index + 2]
            values = columns.data[start:stop]
            if np.all(values == values[0]) and effects[source][0, index] != values[0]:
                fixed = effects[source].tolil()
                fixed[0, index] = values[0]
                effects[source] = fixed.tocsr()
    return Quantity.from_responses(estimate.gravity.nominal, effects)


def _check_visit_match(label, old, new):
    """Compare the same observations at unchanged reporting conditions."""
    required = (
        "acquisition_id",
        "point",
        "station",
        "height_datum",
        "tide_system",
        "correction_basis",
        "instrument",
        "start",
        "end",
    )
    if (
        any(getattr(new, key) != getattr(old, key) for key in required)
        or not _same_height((new.height, old.height))
        or set(new.observation_ids) != set(old.observation_ids)
    ):
        raise ValueError(f"Different acquisition or reporting conditions for {label!r}")


class Occupations(_GravitySeries, Mapping[str, AbsoluteOccupation]):
    """Visits to one physical point at a common reporting height.

    Parameters
    ----------
    visits : mapping of str to AbsoluteOccupation
        Nonempty mapping of distinct visit labels to observations. Its
        iteration order defines the rows of `gravity` and `table`. Labels
        must be nonblank and have no surrounding whitespace.

    Raises
    ------
    TypeError, ValueError
        If a visit is invalid, an acquisition or original observation
        occurs more than once, conventions disagree or shared sources
        have conflicting definitions.

    Notes
    -----
    Stations, marks, local height datums, permanent tide systems and
    correction bases must agree. Transfer each solution to the same
    physical height before assembling the collection. The height check
    allows only floating-point rounding in the unit conversion.

    Coincident times and repeated local drop numbers are allowed.
    Provided observation IDs must be globally scoped. An external
    summary without drop IDs relies on its declared acquisition ID.
    Verify the provenance and correction declarations independently.
    Supply common measurement sources explicitly for shared errors.
    """

    def __init__(self, visits: Mapping[str, AbsoluteOccupation]):
        if not isinstance(visits, Mapping):
            raise TypeError("Supply a mapping of visit IDs to absolute occupations")
        if not visits:
            raise ValueError("Expected at least one occupation")
        self._visits = dict(visits)
        first = next(iter(self._visits.values()))
        acquisitions = {}
        observations = {}
        for label, visit in self._visits.items():
            if _label(label, "visit ID") != label:
                raise ValueError("Unexpected whitespace around visit ID")
            if not isinstance(visit, AbsoluteOccupation):
                raise TypeError(f"Expected an AbsoluteOccupation for {label!r}")
            for name in (
                "station",
                "point",
                "height_datum",
                "tide_system",
                "correction_basis",
            ):
                if getattr(visit, name) != getattr(first, name):
                    raise ValueError(f"Incompatible {name} for visit {label!r}")

            key = visit.acquisition_id
            if key in acquisitions:
                raise ValueError(
                    f"Reused acquisition in {acquisitions[key]!r} and {label!r}"
                )
            acquisitions[key] = label
            for identifier in visit.observation_ids:
                if identifier in observations:
                    raise ValueError(
                        f"Reused observation {identifier!r} in {observations[identifier]!r} and {label!r}"
                    )
                observations[identifier] = label

        if not _same_height(visit.height for visit in self.values()):
            raise ValueError("Transfer occupations to a common reporting height")
        self._gravity = Quantity.stack(visit.gravity for visit in self.values())

    def __len__(self):
        return len(self._visits)

    def __iter__(self):
        return iter(self._visits)

    def __getitem__(self, label):
        return self._visits[label]

    @classmethod
    def from_files(cls, paths, *, sources: SourceRegistry | None = None) -> Occupations:
        """Open and check compatible visits together in the given order.

        Parameters
        ----------
        paths : mapping
            Visit labels to trusted files written by `AbsoluteOccupation.save`.
            The labels define the order of the gravity and covariance axes.
        sources : SourceRegistry, optional
            Check and register sources across these and earlier files. The
            default creates a registry for this collection.

        Returns
        -------
        Occupations
            Independent visits with original source identities. No native
            files, fit solver or online correction service is required.

        Raises
        ------
        OSError, TypeError, ValueError
            If a file cannot be opened, observations overlap or reference
            conditions or source definitions conflict. Failure leaves the
            supplied registry unchanged.
        """
        from gmeterpy.io._absolute import load_occupation

        if not isinstance(paths, Mapping):
            raise TypeError("Supply a mapping of visit IDs to files")
        with _registry(sources).transaction() as staged:
            return cls(
                {key: load_occupation(path, staged) for key, path in paths.items()}
            )

    def with_revision(self, label: str, revision: GABLRevision) -> Occupations:
        """Return a new collection using another revision of one fitted visit.

        Parameters
        ----------
        label : str
            Existing visit ID.
        revision : GABLRevision
            Any revision from the same recorded history, including a new
            child or an earlier solution. The visit declarations carry over.

        Returns
        -------
        Occupations
            Revalidated collection in the original order. All other visits
            and the original collection remain available unchanged.

        Raises
        ------
        KeyError, TypeError, ValueError
            For an unknown visit, a supplied report without fits, a different
            acquisition or revision tree, or incompatible reference conditions.
        """
        from gmeterpy.meters.gabl import GABLRevision

        visit = self[label]
        if visit.revision is None:
            raise ValueError("A supplied report has no fitted GABL revision")
        if not isinstance(revision, GABLRevision):
            raise TypeError("Expected a GABLRevision")
        if (
            visit.revision.history[0].id != revision.history[0].id
            or visit.acquisition_id != revision.acquisition.id
        ):
            raise ValueError(
                f"Different GABL acquisition or revision tree for {label!r}"
            )
        updated = AbsoluteOccupation.from_gabl(
            revision,
            point=visit.point,
            instrument=visit.instrument,
            tide_system=visit.tide_system,
            correction_basis=visit.correction_basis,
        )
        _check_visit_match(label, visit, updated)
        return Occupations(self._visits | {label: updated})

    def changes_from(self, before: Occupations, pairs=None) -> Quantity:
        """Trace the change in each directed difference after a revision.

        Parameters
        ----------
        before : Occupations
            Earlier collection of the same visits. Alignment is by label
            and original acquisition, independent of file order.
        pairs : iterable of (str, str), optional
            Directed (start, end) pairs as in `differences`. The default
            uses all combinations in the **earlier** collection's order.

        Returns
        -------
        Quantity
            Vector of revised minus earlier differences in µGal. Its
            covariance retains shared inputs within and between solutions.

        Raises
        ------
        TypeError, KeyError, ValueError
            For unmatched visits, different reporting conditions, unknown
            endpoints or invalid pairs.
        """
        if not isinstance(before, Occupations):
            raise TypeError("Expected an earlier Occupations collection")
        if self.keys() != before.keys():
            raise ValueError("Expected the same visit labels")
        for label, old in before.items():
            _check_visit_match(label, old, self[label])

        # Cancel unchanged responses before subtracting the endpoints.
        indices = {label: i for i, label in enumerate(self)}
        changes = self.gravity[[indices[label] for label in before]] - before.gravity
        _, result = _directed_differences(before, pairs, changes)
        return result

    def difference(self, start: str, end: str) -> Quantity:
        """Subtract start gravity from end gravity at the common height.

        Parameters
        ----------
        start, end : str
            Two distinct visit IDs, in the desired direction.

        Returns
        -------
        Quantity
            Scalar difference of downward gravity in µGal. Shared errors
            with identical signed responses cancel, including unknowns.

        Raises
        ------
        KeyError, ValueError
            If a visit is missing or the endpoints coincide.
        """
        _check_pair(self, start, end)
        return self[end].gravity - self[start].gravity

    def differences(self, pairs=None) -> OccupationDifferences:
        """Compute several differences with their joint covariance.

        Parameters
        ----------
        pairs : iterable of (str, str), optional
            Directed (start, end) pairs. By default take all combinations
            in collection order, irrespective of observation times.

        Returns
        -------
        OccupationDifferences
            Ordered differences in µGal with common sources preserved.
            See `OccupationDifferences` for pair validation and sign.
        """
        return OccupationDifferences(self, pairs)

    def consistency(self, *, reference: str | None = None) -> OccupationConsistency:
        """Test whether all visits support a single gravity value.

        Parameters
        ----------
        reference : str, optional
            Origin for the difference basis. By default choose the
            smallest evaluated standard uncertainty, breaking ties by
            label. Other visits are ordered by label. The reference
            remains uncertain and is not held fixed.

        Returns
        -------
        OccupationConsistency
            Common gravity and residuals in µGal, signed weights, basis
            contrasts, dimensionless chi-square statistic, degrees of
            freedom and conditional upper-tail probability.

        Raises
        ------
        KeyError
            If the reference label is unknown.
        ValueError
            If fewer than two visits are present or the contrast
            covariance is incomplete, nonfinite or numerically singular.
            Exact constraints require a separate analysis.

        Notes
        -----
        For n visits form n − 1 differences d against the reference.
        The statistic is dᵀ C⁻¹ d for their full covariance C. A shared
        unknown is allowed only when its signed effects cancel in d.
        Fit the common gravity by generalized least squares without
        residual rescaling. Observed screening and weights are fixed.
        Assess physical comparability and station stability separately.

        Examples
        --------
        .. code-block:: python

            from gmeterpy.analysis import Occupations

            visits = Occupations.from_files({"A": "a.gabl", "B": "b.gabl"})
            fit = visits.consistency()
            print(fit.table, fit.chi_square, fit.dof)
        """
        return consistency(self, reference)

    def source_table(self, start: str, end: str) -> pd.DataFrame:
        """Trace shared sources and cancellations for one gravity difference.

        Parameters
        ----------
        start, end : str
            Distinct visit IDs, as in `difference`.

        Returns
        -------
        pandas.DataFrame
            One row per source identity, including correlated blocks.
            Endpoint and net standard contributions are in µGal. A signed
            effect is given for known scalar sources. Covariance in µGal²
            can be negative. Sharing requires overlap of active source
            columns. A shared source cancels if its full response vanishes.
            Unknown magnitudes are NaN and `missing` marks unresolved
            contributions to the difference.
        """
        _check_pair(self, start, end)
        return _source_table(self[start].gravity, self[end].gravity)

    @property
    def gravity(self) -> Quantity:
        """Downward gravity vector in µGal in visit order, retaining dependencies."""
        return self._gravity

    @property
    def table(self) -> pd.DataFrame:
        """Return a detached summary indexed by visit ID in input order.

        The observation span is inclusive in UTC and height is in metres.
        Gravity, statistical error, known subtotal and combined standard
        uncertainty are in µGal. The combined value is missing while any
        unresolved source contributes. `missing` lists those sources.
        """
        rows = []
        for label, visit in self.items():
            budget = visit.gravity.uncertainty
            scatter = visit.statistical_error
            rows.append(
                dict(
                    visit=label,
                    station=visit.station,
                    point=visit.point,
                    instrument=visit.instrument,
                    start=visit.start,
                    end=visit.end,
                    height_m=float(visit.height.magnitude),
                    height_datum=visit.height_datum,
                    tide_system=visit.tide_system,
                    correction_basis=visit.correction_basis,
                    gravity_ugal=float(visit.gravity.nominal.magnitude),
                    statistical_error_ugal=np.nan
                    if scatter is None
                    else float(scatter.magnitude),
                    known_std_ugal=float(budget.known_std.magnitude),
                    std_ugal=np.nan if budget.missing else float(budget.std.magnitude),
                    missing=budget.missing,
                    acquisition_id=visit.acquisition_id,
                    reference=visit.reference,
                )
            )
        return pd.DataFrame(rows).set_index("visit")
