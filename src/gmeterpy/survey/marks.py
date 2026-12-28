"""Tie survey labels and local levels to supplied dated mark solutions."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from thegeodesy.geometry import Site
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
    ties : sequence of LocalTie, optional
        One measured Cartesian displacement from the reference mark to
        the survey mark per solution segment, in segment order. Each
        tie must be dated within its own segment. Omit when the solution
        is already at the survey mark.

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
    ties: tuple[LocalTie, ...] = ()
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
        object.__setattr__(self, "ties", ties)
        solution = self.history
        if ties:
            if len(ties) != len(self.history.segments) or not all(
                isinstance(t, LocalTie) for t in ties
            ):
                raise ValueError("Supply one measured local tie per segment")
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
    """Dated origin, solution reference, height and resulting physical site."""

    mark: SurveyMark
    reference: str
    origin: Site
    offset: HeightAboveMark
    site: Site


@dataclass(frozen=True, slots=True, eq=False)
class ReadingLocation:
    """Locations for one reading, including its scoped installation and decision."""

    id: str
    installation: tuple[str, str, str, int]
    accepted: bool
    sensor: SurveyLocation
    report: SurveyLocation


def _survey_marks(marks, points, datum):
    if not isinstance(marks, Mapping):
        raise TypeError("Supply a mapping of point labels to survey marks")
    selected = {}
    for label in points:
        mark = marks.get(label)
        if not isinstance(mark, SurveyMark) or mark.height_datum != datum:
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
