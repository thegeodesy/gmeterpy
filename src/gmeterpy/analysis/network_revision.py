"""Reprocess one relative network with explicit parent and shared observations."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations

import pandas as pd
from thegeodesy.metrology import Quantity

from gmeterpy.survey.relative import _label

from .differences import _GravitySeries
from .loop_differences import _standard_errors
from .meter_comparison import fit_calibrated_traverse
from .network import RelativeGravityModel, RelativeNetworkFit
from .reduced import RelativeTieBlock


@dataclass(frozen=True, slots=True, eq=False)
class NetworkComparison(_GravitySeries):
    """Paired changes in directed ties between two network revisions."""

    before: NetworkRevision
    after: NetworkRevision
    pairs: tuple
    gravity: Quantity

    @property
    def table(self):
        """Old and new estimates, new minus old and standard uncertainty in µGal."""
        return pd.DataFrame(self.pairs, columns=["start", "end"]).assign(
            before_ugal=self.before.fit.ties(self.pairs).gravity.nominal.magnitude,
            after_ugal=self.after.fit.ties(self.pairs).gravity.nominal.magnitude,
            change_ugal=self.gravity.nominal.magnitude,
            std_ugal=_standard_errors(self.gravity),
        )


def _edit(items, reject, accept, reason):
    if len(set(reject + accept)) != len(reject) + len(accept):
        raise ValueError("Specify each edited reading only once")
    available = {r for item in items for r in item.traverse.readings.ids}
    if not set(reject + accept) <= available:
        raise ValueError("Unknown network reading ID")
    updated = []
    for item in items:
        t = item.traverse
        obs = t.readings
        ids = set(obs.ids)
        for state, keys in ((False, reject), (True, accept)):
            selected = [key for key in keys if key in ids]
            if selected:
                obs = (obs.accept if state else obs.reject)(selected, reason=reason)
        if obs is not t.readings:
            levels = replace(item.levels, traverse=replace(t, readings=obs))
            item = replace(item, levels=levels)
        updated.append(item)
    return tuple(updated)


def _sequence(values):
    return (values,) if isinstance(values, str) else tuple(values)


@dataclass(frozen=True, slots=True, eq=False)
class NetworkRevision:
    """A fitted single-epoch solution with reproducible decisions.

    Use ``start`` and ``revise``. Each fit keeps its own parent, reason
    and complete calibrated input selection. Reduced blocks retain the
    shared signed effects of their contributors.
    """

    fit: RelativeNetworkFit
    reason: str
    parent: NetworkRevision | None = field(repr=False)
    _inputs: tuple = field(repr=False)
    _reject: tuple = ()
    _accept: tuple = ()
    reduced: tuple = ()
    omit: tuple = ()

    @classmethod
    def start(cls, traverses=(), *, model, epoch, reason, ties=()):
        """Adjust the original evidence and retain a root for later comparisons.

        Parameters
        ----------
        traverses : iterable of CalibratedTraverse, optional
            Complete calibrated traverses with their initial selections.
        model : RelativeGravityModel
            Reference point, drift, weighting and optional shifts.
        epoch, reason : str
            Field interval label and reason for this starting selection.
        ties : iterable of RelativeTieBlock, optional
            Independent reductions or external observations.

        Returns
        -------
        NetworkRevision
            Root solution with no parent.

        Raises
        ------
        ValueError
            For incompatible or deficient inputs or a missing reason.
        """
        reason = _label(reason, "reason")
        if not isinstance(model, RelativeGravityModel):
            raise ValueError("Expected a relative gravity model")
        fit = model.adjust(traverses, epoch=epoch, ties=ties)
        return cls(fit, reason, None, fit.problem.traverses)

    @property
    def history(self):
        """Path from the root to this result, including both endpoints."""
        nodes = []
        current = self
        while current is not None:
            nodes.append(current)
            current = current.parent
        return tuple(reversed(nodes))

    def revise(
        self, *, reason, reject=(), accept=(), model=None, reduced=None, omit=None
    ):
        """Refit a new selection without altering the parent or original observations.

        Parameters
        ----------
        reason : str
            Reason for the trial.
        reject, accept : str or iterable of str, optional
            Raw observation IDs to exclude or reinstate. Defaults to no edits.
        model : RelativeGravityModel, optional
            Replacement model, defaulting to the parent model.
        reduced : iterable of (model, serial, loop), optional
            Complete set of traverse keys to replace with adjacent
            calibrated ties. Omit to inherit or supply an empty list
            to return to readings. Each reduction uses the chosen drift
            and independent reading weights, propagating all sources.
        omit : iterable of str, optional
            Complete set of external block names to omit. Defaults to
            the parent's choice. An empty list restores all blocks.

        Returns
        -------
        NetworkRevision
            Child with new adjustment, history and retained shared sources.

        Raises
        ------
        ValueError
            For invalid edits, unavailable information or an invalid fit.

        Notes
        -----
        Reductions discard within-loop diagnostics, zeros and rates.
        A shared zero or an explicit step requires the original readings.
        Even with full covariance, ties can discard information about
        correlated corrections such as changing sensor heights.
        """
        reason = _label(reason, "reason")
        if model is None:
            model = self.fit.problem.model
        if not isinstance(model, RelativeGravityModel):
            raise ValueError("Expected a relative gravity model")
        reject, accept = _sequence(reject), _sequence(accept)
        items = _edit(self._inputs, reject, accept, reason)
        blocks = self.history[0].fit.problem.tie_blocks
        omit = self.omit if omit is None else _sequence(omit)
        reduced = self.reduced if reduced is None else tuple(reduced)
        if len(set(omit)) != len(omit) or not set(omit) <= {b.name for b in blocks}:
            raise ValueError("Check omitted block names")
        if len(set(reduced)) != len(reduced) or not set(reduced) <= {
            i.traverse.key for i in items
        }:
            raise ValueError("Check reduced traverse keys")

        epoch = self.fit.problem.epoch
        direct = []
        ties = [b for b in blocks if b.name not in omit]
        for i, item in enumerate(items):
            if item.traverse.key not in reduced:
                direct.append(item)
                continue
            times = item.traverse.readings.table.utc
            if any(
                shift.meter == item.traverse.meter
                and times.min() < shift.at <= times.max()
                for shift in model.shifts
            ):
                raise ValueError("Keep readings for a meter with an explicit shift")
            loop = fit_calibrated_traverse(item, drift=model.drift)
            ties.append(
                RelativeTieBlock.from_loop(
                    loop.ties(), name=f"traverse-{i + 1}", epoch=epoch
                )
            )

        fit = model.adjust(direct, epoch=epoch, ties=ties)
        return NetworkRevision(fit, reason, self, items, reject, accept, reduced, omit)

    def compare(self, before, pairs=None):
        """Compare adjusted differences with covariance of the paired change.

        Parameters
        ----------
        before : NetworkRevision
            Baseline using the same original observations and error sources.
        pairs : iterable of (str,str), optional
            Directed start and end points. Defaults to all shared pairs
            in baseline point order.

        Returns
        -------
        NetworkComparison
            New minus baseline ties in µGal, with shared errors cancelled.

        Raises
        ------
        ValueError, KeyError
            For unmatched inputs, source identities or endpoints.
        """
        from gmeterpy.io._network import fingerprint

        if not isinstance(before, NetworkRevision):
            raise ValueError("Expected a baseline network revision")
        old, new = before.history[0], self.history[0]
        if old is not new and fingerprint(old, identities=True) != fingerprint(
            new, identities=True
        ):
            raise ValueError("Use the same input network and shared error sources")
        if pairs is None:
            shared = [
                p for p in before.fit.problem.points if p in self.fit.problem.points
            ]
            if len(shared) < 2:
                raise ValueError("Need two common points to compare networks")
            pairs = combinations(shared, 2)
        prior = before.fit.ties(pairs)
        current = self.fit.ties(prior.pairs)
        return NetworkComparison(
            before, self, prior.pairs, current.gravity - prior.gravity
        )

    def recipe(self):
        """Return JSON instructions including the model, decisions and input fingerprint.

        Keep the original prepared observations and software version for
        replay. The recipe includes potentially sensitive field notes.
        """
        from gmeterpy.io._network import recipe

        return recipe(self)

    @classmethod
    def replay(cls, traverses, text, *, ties=()):
        """Verify prepared inputs and repeat each adjustment in a saved history.

        Parameters
        ----------
        traverses : iterable of CalibratedTraverse
            Original prepared inputs, in any order. Use the same fresh
            objects for all recipes that will be compared.
        text : str
            Data-only JSON from ``recipe``.
        ties : iterable of RelativeTieBlock, optional
            Original external blocks with the same values and signed errors.

        Returns
        -------
        NetworkRevision
            Recomputed final fit with all preceding decisions and parents.

        Raises
        ------
        ValueError
            For malformed recipes, changed dependencies, mismatched
            evidence or a failed adjustment.
        """
        from gmeterpy.io._network import replay

        return replay(traverses, ties, text)
