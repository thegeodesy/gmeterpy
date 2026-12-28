"""Review relative traverses together without pooling meter indications."""

from dataclasses import dataclass

import pandas as pd

from .instruments import InstrumentHistory
from .relative import RelativeObservations, _label


@dataclass(frozen=True, slots=True)
class RelativeTraverse:
    """Identify a reviewed traverse and its instrument state.

    Parameters
    ----------
    readings : RelativeObservations
        Assigned loop with exclusions. Use consistent physical point
        labels and combine fragments of one loop before assembly.
    continuity : str
        Name of an uninterrupted state within this model and serial.
        Reuse only if the zero can be linked across traverses. Change
        after a reset.
    tide_system : str
        Declared tidal convention. Verify the flags and corrections
        separately before treating two reductions as compatible.
    evidence : str
        Field record or reason supporting the continuity decision.

    Raises
    ------
    ValueError
        For an incomplete or unassigned loop, blank labels or reversed times in
        acquisition order.
    """

    readings: RelativeObservations
    continuity: str
    tide_system: str
    evidence: str

    def __post_init__(self):
        rows = self.readings
        if not isinstance(rows, RelativeObservations) or not rows.assignments:
            raise ValueError("Confirm station assignments for each traverse")
        for key in ("continuity", "tide_system", "evidence"):
            object.__setattr__(self, key, _label(getattr(self, key), key))
        table = rows.table.sort_values("number")
        if tuple(table.id) != tuple(row[0] for row in rows.assignments[-1].layout):
            raise ValueError("Supply the complete traverse and reject by ID")
        if not table.utc.is_monotonic_increasing:
            raise ValueError("Reversed UTC times within a traverse")

    @property
    def meter(self):
        """Physical (model, serial) identity, preserving leading zeros."""
        return self.readings.instrument, self.readings.serial

    def instrument_configuration(self, history):
        """Check physical identity and continuity for the complete traverse.

        Parameters
        ----------
        history : InstrumentHistory
            Dated log of this model and serial.

        Returns
        -------
        InstrumentConfiguration
            Configuration covering every UTC reading, including exclusions.

        Raises
        ------
        ValueError
            For a different meter, state or incomplete interval.
        """
        if not isinstance(history, InstrumentHistory) or self.meter != (
            history.model,
            history.serial,
        ):
            raise ValueError("Instrument model and serial must match the traverse")
        table = self.readings.table
        if table.utc.isna().any():
            raise ValueError("Missing observation epoch")
        config = history.at(table.utc.min(), table.utc.max())
        if config.continuity != self.continuity:
            raise ValueError("Instrument continuity differs from the traverse")
        return config

    @property
    def key(self):
        """Traverse identity as (model, serial, loop)."""
        return (*self.meter, self.readings.loop)

    @property
    def state(self):
        """Continuity identity as (model, serial, continuity label)."""
        return (*self.meter, self.continuity)


@dataclass(frozen=True, slots=True)
class RelativeSurvey:
    """Assemble traverses at one survey epoch, retaining field decisions.

    Parameters
    ----------
    traverses : iterable of RelativeTraverse
        Different meters may use the same loop name. Give each traverse
        by one instrument a distinct label, even on a repeated route.
    epoch : str
        Field campaign identifier. Simultaneous observations by different
        meters keep separate setups and UTC times.

    Raises
    ------
    ValueError
        For empty input, reused observations (including exclusions),
        duplicate traverse keys, overlapping intervals of one meter,
        or a return to a previous continuity label after a reset.

    Notes
    -----
    Traverses sort by original UTC origin then by key. Check points,
    clocks, heights, scales and corrections before estimating common
    parameters. Modified re-exports can defeat observation ID checks.
    """

    traverses: tuple[RelativeTraverse, ...]
    epoch: str

    def __post_init__(self):
        items = tuple(self.traverses)
        if not items or not all(isinstance(t, RelativeTraverse) for t in items):
            raise ValueError("Expected at least one reviewed relative traverse")
        items = tuple(sorted(items, key=lambda t: (t.readings.origin, t.key)))
        object.__setattr__(self, "traverses", items)
        object.__setattr__(self, "epoch", _label(self.epoch, "epoch"))

        if len({t.key for t in items}) != len(items):
            raise ValueError("Duplicate traverse key, combine fragments first")
        seen = set()
        sources = set()
        previous = {}
        states = set()
        for item in items:
            rows = item.readings
            table = rows.table
            evidence = set(zip(table.source, table.source_line, strict=True))
            if seen.intersection(rows.ids) or sources.intersection(evidence):
                raise ValueError("Reused reading or source row in survey")
            seen.update(rows.ids)
            sources.update(evidence)

            if item.meter in previous:
                end, state = previous[item.meter]
                if rows.origin <= end:
                    raise ValueError(f"Overlapping traverses for {item.meter}")
                if item.state != state and item.state in states:
                    raise ValueError("Cannot reuse a meter state after a reset")
            previous[item.meter] = table.utc.max(), item.state
            states.add(item.state)

    def __getitem__(self, key):
        """Look up a traverse by (model, serial, loop), raising KeyError if absent."""
        for item in self.traverses:
            if item.key == key:
                return item
        raise KeyError(key)

    @property
    def meters(self):
        """Physical meter keys in first appearance order."""
        return tuple(dict.fromkeys(t.meter for t in self.traverses))

    @property
    def points(self):
        """Confirmed marks in first appearance order, including excluded setups."""
        return tuple(self.setups.point.unique())

    @property
    def table(self):
        """Detached rows in traverse and acquisition order, with scoped setup keys.

        Preserves native channels and decisions. Use the traverse's
        ``readings.gravity`` for uncertainty propagation.
        """
        return self._frames(False)

    @property
    def setups(self):
        """Installation summaries in the same order, with counts and UTC bounds."""
        return self._frames(True)

    def route_geometry(self, marks, *, epoch):
        """Inspect the route implied by the reviewed point assignments.

        Parameters
        ----------
        marks : mapping of str to SurveyMark
            One distinct physical mark per assigned point in a common
            frame and ellipsoid, including wholly rejected setups.
        epoch : thegeodesy.referencing.Epoch
            Scalar UTC coordinate epoch for all marks. Choose a common
            epoch so that station motion does not appear as travel.

        Returns
        -------
        pandas.DataFrame
            Setup summaries in acquisition order with the original station
            codes, assignment reason, mark ID, nominal latitude and east
            longitude in degrees. Each incoming leg has a surface distance
            in metres, forward and back azimuths in degrees clockwise from
            north and cumulative distance in metres. Each traverse starts
            at zero with no incoming bearing. Coincident marks have no
            bearings. A bearing at a pole is missing. Multiple shortest
        paths use the geodesic solver's choice of branch.

        Raises
        ------
        ValueError
            For missing or inconsistent marks or missing epoch coverage.

        Notes
        -----
        Distances follow shortest geodesics between nominal mark coordinates.
        They exclude height, actual travel detours and coordinate uncertainty.
        The table records the reference surface, frame and coordinate epoch
        in its attributes. Review this evidence alongside the original field
        record. No assignments, gravity groups or exclusions change.
        """
        from ._routes import route_geometry

        return route_geometry(self, marks, epoch)

    def station_separations(self, marks, *, epoch):
        """Compare every distinct pair of confirmed points in metres.

        Use the mark mapping and scalar UTC epoch of `route_geometry`.
        Return one row per unordered pair in order of first appearance,
        including stations visited by different meters. The DataFrame
        gives point labels, mark IDs, nominal surface separation and
        forward and back azimuths in degrees. Bearings at the poles and
        for zero-length legs are NaN. Multiple shortest paths use the
        same convention as `route_geometry`.
        An isolated station yields an empty table. The result size grows
        quadratically with the number of stations.
        """
        from ._routes import station_separations

        return station_separations(self, marks, epoch)

    def _frames(self, summary):
        frames = []
        for item in self.traverses:
            rows = item.readings
            data = rows.summary() if summary else rows.table.sort_values("number")
            frames.append(
                data.assign(
                    survey_epoch=self.epoch,
                    traverse=[item.key] * len(data),
                    installation=[(*item.key, int(i)) for i in data.setup],
                    meter_state=[item.state] * len(data),
                    tide_system=item.tide_system,
                    continuity_evidence=item.evidence,
                    active_corrections=[rows.active_corrections] * len(data),
                    origin_utc=rows.origin,
                )
            )
        return pd.concat(frames, ignore_index=True)
