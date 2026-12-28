"""Independent controls on reporting level, station velocity and UTC coverage."""

from dataclasses import replace

import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch, Interval


def test_visit_at_moving_mark(layered_visits, survey_mark):
    visit = layered_visits["A"]
    speed = Quantity(1 * u.mm / u.year, uncertainty=0.1)
    zero = Quantity.exact(0 * u.mm / u.year)
    mark = survey_mark(velocity=Quantity.stack([speed, zero, zero]))
    height = Quantity(130 * u.cm, uncertainty=0.2)
    t = Epoch.from_datetime64(visit.start.to_datetime64(), scale="utc")
    years = ((visit.start.value - 1451606400 * 10**9) * 1e-9 + 1) / 31557600

    loc = visit.locate(mark, epoch=t, height=height)

    assert loc.reference == "solution 0"
    assert loc.origin.id == "A-bolt" and loc.site.id == "A-bolt/report"
    assert loc.offset.mark == loc.origin.id
    x = loc.site.position.xyz[0]
    # One leap second since 2016-01-01. Allow two ulps at Earth radius.
    assert_allclose(x.nominal.m_as(u.m), 6371001.3 + 0.001 * years, atol=2e-9, rtol=0)
    assert_allclose(x.covariance(x).m_as(u.mm**2), 4 + (0.1 * years) ** 2, rtol=1e-13)
    assert_allclose(x.covariance(height).m_as(u.mm**2), 4, rtol=1e-13)


def test_visit_spanning_leap_second(layered_visits, survey_mark):
    visit = replace(
        layered_visits["A"],
        start="2016-12-31T23:59:59Z",
        end="2017-01-01T00:00:00.000000001Z",
    )
    midpoint = visit.locate(survey_mark()).site.position.epoch
    leap = Epoch.from_iso("2016-12-31T23:59:60", scale="utc")
    assert int((midpoint - leap).nanoseconds) == 0


def test_coverage_and_labels(layered_visits, survey_mark):
    visit = layered_visits["A"]
    end = Epoch.from_datetime64(visit.end.to_datetime64(), scale="utc")
    with pytest.raises(ValueError, match="single station"):
        visit.locate(survey_mark(change=end))
    for mark in [
        survey_mark("B"),
        survey_mark(point="base"),
        survey_mark(datum="floor"),
    ]:
        with pytest.raises(ValueError, match="station, point"):
            visit.locate(mark)
    with pytest.raises(ValueError, match="outside"):
        visit.locate(survey_mark(), epoch=end + Interval(1))
    with pytest.raises(ValueError, match="height"):
        visit.locate(survey_mark(), height=Quantity.exact(1 * u.m))
