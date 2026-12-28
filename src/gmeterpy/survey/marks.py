"""Tie survey labels and local levels to supplied dated mark solutions."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from thegeodesy import u
from thegeodesy.geometry import LocalFrame, Site
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch, Interval
from thegeodesy.referencing.stations import HeightAboveMark, LocalTie, StationHistory

from .relative import _label


def _utc(stamp):
    return Epoch.from_datetime64(stamp.to_datetime64(), scale="utc", precision=9)


def _elapsed(later, earlier):
    if not isinstance(later, Epoch) or later.shape:
        raise ValueError("Supply a scalar UTC epoch")
    if later.scale != "utc" or later.leap_seconds_sha256 != earlier.leap_seconds_sha256:
        raise ValueError("Use UTC epochs with the same leap-second table")
    return int((later - earlier).nanoseconds)


@dataclass(frozen=True, slots=True, eq=False)
class LocalOffset:
    """A measured mark or instrument displacement in local ellipsoid axes.

    Parameters
    ----------
    start, end : str
        Distinct physical identifiers. The displacement is end minus start.
    delta : thegeodesy.metrology.Quantity or pint.Quantity
        Three lengths in the stated axis order. A plain quantity is exact.
    epoch : Epoch
        Scalar UTC measurement epoch. The origin must have a valid
        solution at this epoch.
    reference : str
        Identifier of the measurement or field record.
    axes : {'ENU', 'NED'}, optional
        East, north, up (default) or north, east, down. Up follows the
        ellipsoid normal at the start mark.
    pole_longitude : pint.Quantity, optional
        Exact meridian defining east. Required only at a pole.

    Notes
    -----
    Convert once at the measurement epoch using the origin's orientation
    and its uncertainty. A survey mark stores the resulting Cartesian tie
    with its source reference. Keep the original local reading in the
    field record. This offset alone supplies no gravity transfer.
    """

    start: str
    end: str
    delta: Quantity | u.Quantity
    epoch: Epoch
    reference: str
    axes: str = "ENU"
    pole_longitude: u.Quantity | None = None

    def __post_init__(self):
        for name in ("start", "end", "reference"):
            object.__setattr__(self, name, _label(getattr(self, name), name))
        if self.start == self.end:
            raise ValueError("Supply distinct origin and target IDs")
        if (
            not isinstance(self.epoch, Epoch)
            or self.epoch.shape
            or self.epoch.scale != "utc"
        ):
            raise ValueError("Supply a scalar UTC measurement epoch")
        if not isinstance(self.axes, str) or self.axes not in ("ENU", "NED"):
            raise ValueError("Choose ENU or NED axes")
        if self.pole_longitude is not None:
            if (
                not isinstance(self.pole_longitude, u.Quantity)
                or self.pole_longitude.shape
            ):
                raise ValueError("Supply an exact scalar meridian")
            object.__setattr__(self, "pole_longitude", self.pole_longitude.copy())
        delta = self.delta
        if isinstance(delta, u.Quantity):
            delta = Quantity.exact(delta)
        if not isinstance(delta, Quantity) or delta.nominal.shape != (3,):
            raise ValueError("Supply three measured lengths")
        object.__setattr__(self, "delta", delta.to(u.m))

    def to_tie(self, origin):
        """Resolve a measured offset to one dated Cartesian LocalTie.

        Supply the start Site propagated to the measurement epoch.
        Raise ValueError for a different mark or epoch or if the local
        axes are undefined. The result retains signed responses from
        both the origin and the measured displacement.
        """
        if not isinstance(origin, Site) or origin.id != self.start:
            raise ValueError("Wrong start mark for local offset")
        p = origin.position
        if _elapsed(self.epoch, p.epoch) != 0:
            raise ValueError("Use the origin at the measurement epoch")
        frame = LocalFrame(p, self.axes, self.pole_longitude)
        delta = frame.rotate(self.delta, inverse=True)
        return LocalTie(
            self.start,
            self.end,
            delta,
            p.ellipsoid,
            p.frame,
            self.epoch,
            self.reference,
        )


@dataclass(frozen=True, slots=True, eq=False)
class SurveyMark:
    """Associate a physical mark with a station and a local height origin.

    Parameters
    ----------
    station, point : str
        Station name and local mark label in the survey.
    height_datum : str
        Local zero at this mark. Heights must be signed along its
        ellipsoid normal, positive upwards. Convert plumb-line offsets
        separately using a measured tie.
    history : StationHistory
        Dated solutions for a single reference mark in a single frame
        with UTC epochs. Supply zero velocity explicitly for a fixed mark.
    ties : sequence of LocalTie or LocalOffset, optional
        One measured Cartesian or local displacement from the reference mark to
        the survey mark per solution segment, in segment order. Each
        tie must be dated within its own segment. Omit when the solution
        is already at the survey mark. Store all ties as Cartesian LocalTie
        objects for replay.

    Notes
    -----
    The survey mark shares the reference velocity within each segment.
    Its position is X(t) + delta, with delta equal to target minus
    reference in the same frame. Split the history and supply a new
    tie at each discontinuity. The resulting `solution` retains the
    uncertainty of both the displacement and the station motion.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.referencing import Epoch, Interval
    >>> from thegeodesy.referencing.stations import StationHistory, StationSegment
    >>> from gmeterpy.survey import SurveyMark
    >>> t = Epoch.from_iso("2025-01-01", scale="utc")
    >>> surface = Ellipsoid("sphere", "Earth", 6371*u.km, 0)
    >>> p = Position([6370999, 0, 0]*u.m, surface, "test", t)
    >>> sol = StationSegment(Site("A-1", p), [0, 0, 0]*u.m/u.year,
    ...                      t, t + Interval(86400*10**9), "fixed")
    >>> mark = SurveyMark("A", "bolt", "mark", StationHistory([sol]))
    >>> site = mark.locate(t, 100*u.cm, point="A-report").site
    >>> float(site.position.spherical.radius.nominal.m_as(u.m))
    6371000.0
    """

    station: str
    point: str
    height_datum: str
    history: StationHistory
    ties: tuple[LocalTie | LocalOffset, ...] = ()
    solution: StationHistory = field(init=False, repr=False)

    def __post_init__(self):
        for name in ("station", "point", "height_datum"):
            object.__setattr__(self, name, _label(getattr(self, name), name))
        if not isinstance(self.history, StationHistory):
            raise TypeError("Supply a StationHistory")
        if self.history.segments[0].start.scale != "utc":
            raise ValueError("Station solutions must use UTC")

        if not isinstance(self.ties, (tuple, list)):
            raise TypeError("Supply the local ties in segment order")
        ties = tuple(self.ties)
        solution = self.history
        if ties:
            if len(ties) != len(self.history.segments) or not all(
                isinstance(t, LocalTie | LocalOffset) for t in ties
            ):
                raise ValueError("Supply one measured local tie per segment")
            ties = tuple(
                t.to_tie(s.at(t.epoch)) if isinstance(t, LocalOffset) else t
                for s, t in zip(self.history.segments, ties, strict=True)
            )
            segments = []
            for segment, tie in zip(self.history.segments, ties, strict=True):
                # Validate the actual measurement epoch. Keep the original
                # coordinate epoch so the shared velocity acts only once.
                target = tie.apply(segment.at(tie.epoch))
                origin = segment.site.position
                position = replace(origin, xyz=origin.xyz + tie.delta)
                segments.append(
                    replace(segment, site=replace(target, position=position))
                )
            solution = StationHistory(segments)
        object.__setattr__(self, "ties", ties)
        object.__setattr__(self, "solution", solution)

    @property
    def id(self):
        """Unique mark ID shared by all dated solutions."""
        return self.solution.segments[0].site.id

    def _covering(self, start, end):
        for segment in self.solution.segments:
            if _elapsed(start, segment.start) >= 0 and _elapsed(end, segment.end) < 0:
                return segment
        raise ValueError(f"No single station solution covers the interval at {self.id}")

    def locate(self, epoch, height, *, point):
        """Locate a sensor or reporting point along the dated mark normal.

        Parameters
        ----------
        epoch : Epoch
            Scalar UTC instant in a valid solution segment.
        height : pint.Quantity or thegeodesy.metrology.Quantity
            Scalar length above the mark, stored in metres. A plain length
            is treated as exact. Reuse measured inputs to retain covariance.
        point : str
            Identifier for the offset point, distinct from the mark ID.

        Returns
        -------
        SurveyLocation
            Propagated mark and offset site with first-order uncertainty.

        Raises
        ------
        ValueError
            For invalid epochs, missing coverage or an ambiguous target.
        """
        segment = self._covering(epoch, epoch)
        origin = segment.at(epoch)
        offset = HeightAboveMark(self.id, height)
        return SurveyLocation(
            self, segment.reference, origin, offset, offset.locate(origin, point=point)
        )

    def locate_installation(self, offset):
        """Locate an instrument from a measured three-dimensional offset.

        Parameters
        ----------
        offset : LocalOffset
            Displacement from this survey mark to the sensor at the
            installation epoch. Include all three components once.

        Returns
        -------
        SurveyLocation
            Propagated mark, measured Cartesian tie and sensor site.
            No reporting height or gravity correction is applied.

        Raises
        ------
        TypeError, ValueError
            For a missing solution, invalid offset or different start mark.

        Examples
        --------
        >>> from thegeodesy.geometry import Ellipsoid, Position
        >>> from thegeodesy.referencing.stations import StationSegment
        >>> t=Epoch.from_iso("2025-01-01",scale="utc")
        >>> p=Position([6371,0,0]*u.km,Ellipsoid("s","Earth",6371*u.km,0),"F",t)
        >>> seg=StationSegment(Site("A",p),[0,0,0]*u.m/u.year,t,t+Interval(10**9),"static")
        >>> mark=SurveyMark("A","bolt","mark",StationHistory([seg]))
        >>> setup=LocalOffset("A","sensor",[2,3,-1]*u.m,t,"setup 1",axes="NED")
        >>> mark.locate_installation(setup).site.position.xyz.nominal.m_as(u.m).tolist()
        [6371001.0, 3.0, 2.0]
        """
        if not isinstance(offset, LocalOffset):
            raise TypeError("Supply a measured LocalOffset")
        segment = self._covering(offset.epoch, offset.epoch)
        origin = segment.at(offset.epoch)
        tie = offset.to_tie(origin)
        return SurveyLocation(self, segment.reference, origin, tie, tie.apply(origin))

    def _visit(self, start, end, height, epoch):
        self._covering(start, end)
        duration = _elapsed(end, start)
        if epoch is None:
            epoch = start + Interval(duration // 2)
        if not 0 <= _elapsed(epoch, start) <= duration:
            raise ValueError("Reporting epoch outside observation interval")
        return self.locate(epoch, height, point=f"{self.id}/report")


@dataclass(frozen=True, slots=True, eq=False)
class SurveyLocation:
    """Dated origin, solution reference, displacement and resulting physical site."""

    mark: SurveyMark
    reference: str
    origin: Site
    offset: HeightAboveMark | LocalTie
    site: Site


@dataclass(frozen=True, slots=True, eq=False)
class ReadingLocation:
    """Locations for one reading, including its scoped installation and decision."""

    id: str
    installation: tuple[str, str, str, int]
    accepted: bool
    sensor: SurveyLocation
    report: SurveyLocation


_ANY_DATUM = object()


def _survey_marks(marks, points, datum=_ANY_DATUM):
    if not isinstance(marks, Mapping):
        raise TypeError("Supply a mapping of point labels to survey marks")
    selected = {}
    for label in points:
        mark = marks.get(label)
        if not isinstance(mark, SurveyMark) or (
            datum is not _ANY_DATUM and mark.height_datum != datum
        ):
            raise ValueError(f"Check mark and height datum for {label}")
        selected[label] = mark
    if len({m.id for m in selected.values()}) != len(selected) or len(
        {(m.station, m.point) for m in selected.values()}
    ) != len(selected):
        raise ValueError("Distinct points need distinct survey marks")
    positions = [m.solution.segments[0].site.position for m in selected.values()]
    if any(
        p.frame != positions[0].frame or p.ellipsoid != positions[0].ellipsoid
        for p in positions
    ):
        raise ValueError("Use one frame and ellipsoid throughout the survey")
    return selected
