"""Geometric controls for reviewed station assignments and meter changes."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.geometry import Position
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.stations import StationHistory

from gmeterpy.meters.scintrex import ScintrexCG5, ScintrexCG6
from gmeterpy.survey import RelativeSurvey, RelativeTraverse

T = Epoch.from_iso("2020-01-01", scale="utc")
ARC = 6371000 * np.pi / 180


def _mark(factory, name, lat, lon):
    mark = factory(name)
    seg = mark.history.segments[0]
    p = seg.site.position
    point = Position.from_geodetic(
        lat * u.deg,
        lon * u.deg,
        20 * u.m,
        ellipsoid=p.ellipsoid,
        frame=p.frame,
        epoch=p.epoch,
    )
    if abs(lat) == 90:
        point = replace(point, xyz=Quantity(point.xyz.nominal, uncertainty=[0.01] * 3))
    return replace(
        mark,
        history=StationHistory([replace(seg, site=replace(seg.site, position=point))]),
    )


def _visit(rows):
    return RelativeTraverse(rows, "zero", "zero tide", "field book")


def test_reviewed_points_preserve_raw_codes_rejections_and_repeated_setups(
    traverse, survey_mark
):
    raw = traverse("AAAA")
    before = raw.table
    rows = raw.assign({raw.ids[1]: "B"}, starts=[raw.ids[3]], reason="observer log")
    obs = rows.reject(raw.ids[1], reason="unstable").take(rows.ids[::-1])
    survey = RelativeSurvey([_visit(obs)], "day")
    marks = {
        "A": _mark(survey_mark, "A", 0, 179),
        "B": _mark(survey_mark, "B", 0, -179),
    }
    with pytest.raises(ValueError, match="B"):
        survey.route_geometry({"A": marks["A"]}, epoch=T)

    route = survey.route_geometry(marks, epoch=T)

    assert route.point.tolist() == list("ABAA")
    assert route.original_codes.tolist() == [("A",)] * 4
    assert route.assignment_reason.tolist() == ["observer log"] * 4
    assert route.accepted.tolist() == [1, 0, 1, 1]
    assert route.attrs["coordinate_epoch"] == T
    assert route.attrs["frame"] == "test"
    # Surface arcs ignore the 20 m height. Allow round-off from
    # Cartesian recovery and longitude wrapping, a few Earth-radius ulps.
    assert_allclose(route.distance_m, [0, 2 * ARC, 2 * ARC, 0], atol=2e-8, rtol=0)
    assert_allclose(
        route.cumulative_m, [0, 2 * ARC, 4 * ARC, 4 * ARC], atol=4e-8, rtol=0
    )
    assert_allclose(route.azimuth_deg, [np.nan, 90, -90, np.nan], atol=1e-12, rtol=0)
    assert_allclose(
        route.back_azimuth_deg, [np.nan, -90, 90, np.nan], atol=1e-12, rtol=0
    )
    route.loc[0, "point"] = "changed"
    pd.testing.assert_frame_equal(raw.table, before)
    assert survey.points == ("A", "B")


def test_route_restarts_and_station_pairs_span_meters(prepared, survey_mark):
    first = prepared("AAB", [1, 2, 3], meter=ScintrexCG5, reverse=True).traverse
    second = prepared("BC", [4, 5], meter=ScintrexCG6, start=4).traverse
    survey = RelativeSurvey([second, first], "campaign")
    marks = {
        k: _mark(survey_mark, k, y, x)
        for k, y, x in (("A", 0, 0), ("B", 0, 90), ("C", 90, 42))
    }

    route = survey.route_geometry(marks, epoch=T)
    pairs = survey.station_separations(marks, epoch=T)

    assert route.traverse.tolist() == [first.key, first.key, second.key, second.key]
    assert route.original_codes.iloc[0] == ("A", "A")
    assert_allclose(route.cumulative_m, [0, 90 * ARC, 0, 90 * ARC], rtol=2e-15)
    assert pairs.start.tolist() == ["A", "A", "B"]
    assert pairs.end.tolist() == ["B", "C", "C"]
    assert_allclose(pairs.distance_m, 90 * ARC, rtol=2e-15)
    assert_allclose(pairs.azimuth_deg, [90, 0, 0], atol=1e-13, rtol=0)
    assert_allclose(pairs.back_azimuth_deg, [-90, np.nan, np.nan], atol=1e-13, rtol=0)


def test_single_setup_and_invalid_coverage(traverse, survey_mark):
    survey = RelativeSurvey([_visit(traverse("AA"))], "day")
    marks = {"A": survey_mark()}
    assert survey.route_geometry(marks, epoch=T).cumulative_m.tolist() == [0]
    assert survey.station_separations(marks, epoch=T).empty
    with pytest.raises(ValueError):
        survey.route_geometry(marks, epoch=Epoch.from_iso("2010-01-01", scale="utc"))
    survey = RelativeSurvey([_visit(traverse("AB"))], "day")
    with pytest.raises(ValueError, match="frame"):
        survey.route_geometry(dict(marks, B=survey_mark("B", frame="other")), epoch=T)
    with pytest.raises(ValueError, match="distinct"):
        survey.station_separations(dict(marks, B=marks["A"]), epoch=T)


def test_common_epoch_uses_station_motion_and_tie(traverse, survey_mark):
    from thegeodesy.referencing import Interval

    from gmeterpy.survey import LocalOffset

    survey = RelativeSurvey([_visit(traverse("ABA"))], "day")
    base = survey_mark("ref", velocity=[0, 2, 0] * u.m / u.year)
    t = base.history.segments[0].start
    tie = LocalOffset(base.id, "B-bolt", [1, 0, 0] * u.m, t, "initial survey")
    marks = {"A": survey_mark(), "B": replace(base, station="B", ties=[tie])}
    year = Interval(31557600 * 10**9)

    route = survey.route_geometry(marks, epoch=t + year)
    expected = 6371000 * np.arctan2(3, 6371000)
    assert_allclose(route.distance_m, [0, expected, expected], atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match="scales"):
        survey.route_geometry(marks, epoch=t.to_scale("tt"))
