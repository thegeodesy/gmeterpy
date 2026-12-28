"""Controlled UTC survey geometry for both instrument families."""

import pytest
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.stations import StationHistory, StationSegment

from gmeterpy.survey import SurveyMark


@pytest.fixture
def survey_mark():
    def make(
        station="A",
        *,
        point="bolt",
        datum="mark",
        frame="test",
        change=None,
        velocity=None,
        x=6371000,
    ):
        start = Epoch.from_iso("2016-01-01", scale="utc")
        end = Epoch.from_iso("2030-01-01", scale="utc")
        surface = Ellipsoid("sphere", "Earth", 6371 * u.km, 0)
        p = Position([x, 0, 0] * u.m, surface, frame, start)
        site = Site(f"{station}-{point}", p)
        if velocity is None:
            velocity = [0, 0, 0] * u.m / u.year
        bounds = [start, end] if change is None else [start, change, end]
        segments = [
            StationSegment(site, velocity, a, b, f"solution {i}")
            for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True))
        ]
        return SurveyMark(station, point, datum, StationHistory(segments))

    return make


@pytest.fixture
def tied_mark(survey_mark):
    from thegeodesy.referencing.stations import LocalTie

    def make(station, delta, *, change=None, velocity=None):
        base = survey_mark("origin", change=change, velocity=velocity)
        ties = []
        for i, seg in enumerate(base.history.segments):
            p = seg.site.position
            ties.append(
                LocalTie(
                    base.id,
                    station + "-mark",
                    delta,
                    p.ellipsoid,
                    p.frame,
                    seg.start,
                    f"tie {i}",
                )
            )
        return SurveyMark(station, "bolt", "mark", base.history, ties)

    return make
