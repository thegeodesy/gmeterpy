"""Branch and compare reductions of a single reviewed relative traverse."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from numbers import Integral

import pandas as pd
from thegeodesy import u
from thegeodesy.metrology import Quantity, QuantityState

from gmeterpy.models import VerticalGravityProfile
from gmeterpy.survey.relative import RelativeObservations, _label

from .differences import _GravitySeries
from .loop_differences import _standard_errors
from .relative import LoopAdjustment, _metres, fit_relative_loop


@dataclass(frozen=True, slots=True, eq=False)
class LoopComparison(_GravitySeries):
    """Signed changes between reductions of the same readings.

    Attributes
    ----------
    before, after : LoopRevision
        Baseline and alternative, with their original selections.
    pairs : tuple of (str, str)
        Directed ties, ordered as requested.
    gravity : Quantity
        New minus old estimates of each end-minus-start difference
        in µGal. Its covariance includes the shared observations.
    drift_rate : Quantity or None
        Rate change in µGal/h when both reductions estimate a rate.
    """

    before: LoopRevision = field(repr=False)
    after: LoopRevision = field(repr=False)
    pairs: tuple[tuple[str, str], ...]
    gravity: Quantity
    drift_rate: Quantity | None

    @property
    def table(self):
        """Return the two estimates, signed change and its standard uncertainty."""
        table = pd.DataFrame(self.pairs, columns=["start", "end"])
        for name, result in (("before", self.before), ("after", self.after)):
            table[name + "_ugal"] = result.fit.ties(
                self.pairs
            ).gravity.nominal.magnitude
        table["change_ugal"] = self.gravity.nominal.magnitude
        table["std_ugal"] = _standard_errors(self.gravity)
        return table

    @property
    def added(self):
        """Newly accepted reading IDs in acquisition order."""
        return _added(self.after, self.before)

    @property
    def removed(self):
        """Newly excluded reading IDs in acquisition order."""
        return _added(self.before, self.after)


def _added(after, before):
    old = set(before.fit.table.id)
    return tuple(i for i in after.fit.table.id if i not in old)


def _ids(values):
    return (values,) if isinstance(values, str) else tuple(values)


def _same_readings(a, b):
    """Check exact cancellation in the original source basis after alignment."""
    if (a.loop, a.origin, a.active_corrections) != (
        b.loop,
        b.origin,
        b.active_corrections,
    ):
        return False
    if a.gravity is b.gravity:
        return True
    if set(a.ids) != set(b.ids):
        return False
    positions = b._positions(a.ids)
    keys = ["utc", "source", "source_line"]
    if not a.table[keys].equals(b.table.iloc[positions][keys].reset_index(drop=True)):
        return False
    difference = a.gravity - b.gravity[positions]
    state = QuantityState.capture(difference)
    return not state.nominal.magnitude.any() and not any(
        effect.data.any() for effect in state.effects
    )


@dataclass(frozen=True, slots=True, eq=False)
class LoopRevision:
    """One fitted selection with a reason and an optional parent.

    Use ``start`` to fit the first selection, then ``revise`` or
    ``window`` on the intended parent. The input readings and station
    interpretation are fixed throughout a history.

    Attributes
    ----------
    fit : LoopAdjustment
        Solution, diagnostic tables and original observation decisions.
    reason : str
        Explanation of this reduction.
    parent : LoopRevision or None
        Previous selection. None for the initial reduction.
    sample_window : tuple of int or None
        Inclusive sample bounds applied in this step, if any.
    """

    fit: LoopAdjustment
    reason: str
    parent: LoopRevision | None = field(repr=False)
    _settings: tuple = field(repr=False)
    _reject: tuple = field(default=(), repr=False)
    _accept: tuple = field(default=(), repr=False)
    sample_window: tuple[int, int] | None = None

    @classmethod
    def start(
        cls,
        observations,
        *,
        reason,
        drift,
        weighting="uncertainty",
        reference=None,
        heights=None,
        height_datum=None,
        profiles=None,
        height=None,
    ):
        """Fit the first revision using the approved station layout.

        Parameters
        ----------
        observations : RelativeObservations
            Complete assigned collection, including excluded readings.
        reason : str
            Nonempty evidence or purpose of the initial reduction.
        drift : {'none', 'linear'}
            Fit a fixed zero or include a linear drift.
        weighting : {'uncertainty', 'equal'}, optional
            Inverse-variance weights by default.
        reference : str, optional
            Fixed local datum, defaulting to the first accepted point.
        heights : mapping of int to pint.Quantity, optional
            Fixed sensor heights by setup, positive up. Include any setup
            that might be reinstated later.
        height_datum : str, optional
            Required local height origin for declared heights.
        profiles : mapping of str to VerticalGravityProfile, optional
            Fixed profiles keyed by point, as in ``fit_relative_loop``.
        height : pint.Quantity, optional
            Reporting height when transferring with profiles.

        Returns
        -------
        LoopRevision
            Root of a new history with fixed observations and geometry.

        Raises
        ------
        ValueError
            For a blank reason, incomplete traverse, incompatible
            geometry or a selection that cannot be adjusted.
        """
        reason = _label(reason, "reason")
        if not isinstance(observations, RelativeObservations):
            raise ValueError("Expected an assigned relative traverse")
        if (
            len(observations.ids)
            != observations._last_number - observations._origin[0] + 1
        ):
            raise ValueError("Start from the complete traverse and reject by ID")
        sensor = None
        if heights is not None:
            if any(
                isinstance(i, bool) or not isinstance(i, Integral) or i < 1
                for i in heights
            ):
                raise ValueError("Expected positive setup numbers")
            sensor = tuple(sorted((int(i), _metres(h)) for i, h in heights.items()))
        curves = None
        if profiles is not None:
            if any(
                not isinstance(profile, VerticalGravityProfile)
                or name != profile.station
                for name, profile in profiles.items()
            ):
                raise ValueError("Expected profiles keyed by point")
            curves = tuple(profiles[name] for name in sorted(profiles))
        settings = (
            sensor,
            height_datum,
            curves,
            None if height is None else _metres(height),
        )
        fit = _fit(observations, settings, drift, weighting, reference)
        return cls(fit, reason, None, settings)

    def revise(
        self,
        *,
        reason,
        reject=(),
        accept=(),
        drift=None,
        weighting=None,
        reference=None,
    ):
        """Fit an alternative selection or model while retaining this solution.

        Parameters
        ----------
        reason : str
            Nonempty explanation, also recorded on each affected reading.
        reject, accept : str or iterable of str, optional
            Disjoint IDs to exclude or reinstate. Defaults to no edits.
        drift, weighting, reference : str, optional
            Replacement options as in ``start``. Omitted options inherit
            the parent values, including the original datum.

        Returns
        -------
        LoopRevision
            Child fit with the same observation errors, geometry and time
            origin. Subsequent changes to this child leave siblings intact.

        Raises
        ------
        KeyError, ValueError
            For missing IDs, conflicting decisions or an invalid fit.
        """
        reject, accept = _ids(reject), _ids(accept)
        reason = _label(reason, "reason")
        if set(reject).intersection(accept):
            raise ValueError("Cannot exclude and reinstate the same reading")
        obs = self.fit.observations
        if reject:
            obs = obs.reject(reject, reason=reason)
        if accept:
            obs = obs.accept(accept, reason=reason)
        model = "none" if self.fit.drift_rate is None else "linear"
        fit = _fit(
            obs,
            self._settings,
            model if drift is None else drift,
            self.fit.weighting if weighting is None else weighting,
            self.fit.reference if reference is None else reference,
        )
        return LoopRevision(fit, reason, self, self._settings, reject, accept)

    def window(self, first, last, *, reason):
        """Limit accepted readings to an inclusive sample window per setup.

        Parameters
        ----------
        first, last : int
            Positive, one-based bounds on original sample numbers.
        reason : str
            Reason recorded on the revision and every new exclusion.

        Returns
        -------
        LoopRevision
            New fit retaining any earlier exclusions. Start from the
            same parent to compare a wider or shifted window.

        Raises
        ------
        ValueError
            For invalid bounds, an empty selection or an unidentifiable fit.
        """
        if (
            any(
                isinstance(i, bool) or not isinstance(i, Integral)
                for i in (first, last)
            )
            or not 1 <= first <= last
        ):
            raise ValueError("Expected positive inclusive sample bounds")
        active = self.fit.table
        outside = ~active["sample"].between(first, last)
        trial = self.revise(reject=active.loc[outside, "id"], reason=reason)
        return replace(trial, sample_window=(int(first), int(last)))

    def compare(self, before, pairs=None):
        """Compare this revision minus a baseline with shared error propagation.

        Parameters
        ----------
        before : LoopRevision
            Baseline from the same history, or replayed on the same
            unreviewed collection with the same layout and geometry.
        pairs : iterable of (str, str), optional
            Default uses the baseline's successive distinct points.
            Both solutions must include each requested point.

        Returns
        -------
        LoopComparison
            Tie changes and joint covariance, membership differences and
            the rate change when both fits estimate linear drift.

        Raises
        ------
        KeyError, ValueError
            For incompatible histories or unavailable ties.
        """
        if not isinstance(before, LoopRevision):
            raise TypeError("Expected a loop revision")
        a, b = self.fit.observations, before.fit.observations
        if (
            not _same_readings(a, b)
            or a.assignments != b.assignments
            or self._settings != before._settings
        ):
            raise ValueError(
                "Compare selections from the same readings, layout and geometry"
            )
        original = before.fit.ties(pairs)
        revised = self.fit.ties(original.pairs)
        rate = None
        if self.fit.drift_rate is not None and before.fit.drift_rate is not None:
            rate = self.fit.drift_rate - before.fit.drift_rate
        return LoopComparison(
            before, self, original.pairs, revised.gravity - original.gravity, rate
        )

    @property
    def history(self):
        """Revisions from the original reduction to this one, in decision order."""
        entries = []
        current = self
        while current is not None:
            entries.append(current)
            current = current.parent
        return tuple(reversed(entries))

    def recipe(self):
        """Return a portable JSON recipe for this complete branch of decisions.

        Returns
        -------
        str
            Versioned text with input fingerprint, station layouts, edits,
            fit settings, height data and reasons. Treat it as field data.
            Keep the original exports and import settings separately.
            Replay re-estimates every fit without loading executable code.
        """
        from gmeterpy.io._loop import recipe

        return recipe(self)

    @classmethod
    def replay(cls, observations, text):
        """Repeat a recorded branch using matching, newly imported readings.

        Parameters
        ----------
        observations : RelativeObservations
            Complete unassigned, unreviewed observations with the original
            serial, loop, file contents, numbering, clock conversion,
            correction results and reading uncertainties.
        text : str
            JSON returned by ``recipe``.

        Returns
        -------
        LoopRevision
            Final revision. The parent chain shares the fresh input
            errors, so revisions in this chain can be compared directly.

        Raises
        ------
        ValueError
            For changed inputs, invalid decisions or an unsupported version.
        """
        from gmeterpy.io._loop import replay

        return replay(observations, text)


def _fit(observations, settings, drift, weighting, reference):
    sensor, datum, curves, target = settings
    return fit_relative_loop(
        observations,
        drift=drift,
        weighting=weighting,
        reference=reference,
        heights=None if sensor is None else {i: h * u.m for i, h in sensor},
        height_datum=datum,
        profiles=None if curves is None else {p.station: p for p in curves},
        height=None if target is None else target * u.m,
    )
