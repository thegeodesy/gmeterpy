"""Instrument locations and measured ties at their actual epochs."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch, Interval
from thegeodesy.referencing.stations import LocalTie, StationHistory, StationSegment

from gmeterpy.survey import LocalOffset, SurveyMark

T = Epoch.from_iso("2020-01-01", scale="utc")
YEAR = Interval(31557600 * 10**9)
E = Ellipsoid("sphere", "test", 100 * u.m, 0)


def _mark(xyz, velocity=None):
    point = Position(xyz, E, "F", T)
    if velocity is None:
        velocity = [0, 0, 0] * u.m / u.year
    segment = StationSegment(
        Site("origin", point), velocity, T, T + YEAR + YEAR + YEAR, "solution"
    )
    return SurveyMark("A", "bolt", "mark", StationHistory([segment]))


def test_tilt_at_measurement_is_applied_once_before_station_motion():
    # At measurement the horizontal radius is 125 and the normal
    # has direction (4,3,0)/5. At reporting the station has moved on.
    velocity = Quantity([0, 75, 0] * u.m / u.year, uncertainty=[0, 1, 0])
    mark = _mark([100, 0, 0] * u.m, velocity)
    offset = LocalOffset("origin", "bolt", [0, 0, 500] * u.cm, T + YEAR, "field 3")
    tied = replace(mark, ties=[offset])
    assert isinstance(tied.ties[0], LocalTie)
    assert_allclose(tied.ties[0].delta.nominal.m_as(u.m), [4, 3, 0], rtol=1e-15)
    target = tied.locate(T + YEAR + YEAR, 0 * u.m, point="report").site.position
    assert_allclose(target.xyz.nominal.m_as(u.m), [104, 153, 0], rtol=1e-15)
    # The derivative of the normal is (I - n n.T) / radius.
    expected = np.array([0, 2, 0]) + 5 / 125 * np.array([-0.48, 0.64, 0])
    signed = target.xyz.covariance(velocity[1]).m_as(u.m**2 / u.year)
    assert_allclose(signed.ravel(), expected, rtol=2e-15, atol=0)


@pytest.mark.parametrize("axes,components", [("ENU", [2, 3, 4]), ("NED", [3, 2, -4])])
def test_installation_direction_and_shared_height(axes, components):
    mark = _mark([100, 0, 0] * u.m)
    delta = Quantity(components * u.cm, uncertainty=[0, 0, 1])
    offset = LocalOffset("origin", "meter", delta, T, "log", axes)
    setup = mark.locate_installation(offset)
    assert setup.site.id == "meter" and setup.reference == "solution"
    assert setup.offset.reference == "log"
    xyz = setup.site.position.xyz
    assert_allclose(xyz.nominal.m_as(u.cm), [10004, 2, 3], rtol=2e-15)
    response = xyz[0].covariance(delta[2]).m_as(u.cm**2)
    assert_allclose(response, 1 if axes == "ENU" else -1, rtol=2e-15)


def test_polar_installation_and_invalid_measurements():
    mark = _mark([0, 0, 100] * u.m)
    offset = LocalOffset("origin", "sensor", [1, 2, 3] * u.m, T, "log")
    with pytest.raises(ValueError, match="meridian"):
        mark.locate_installation(offset)
    meridian = 90.0 * u.deg
    polar = replace(offset, pole_longitude=meridian)
    meridian[...] = 0 * u.deg
    loc = mark.locate_installation(polar)
    assert_allclose(loc.site.position.xyz.nominal.m_as(u.m), [-1, -2, 103])
    for bad in (
        dict(delta=3 * u.m),
        dict(delta=[1, 2, 3] * u.s),
        dict(axes="NEU"),
        dict(epoch=T.to_scale("tt")),
    ):
        with pytest.raises(ValueError):
            replace(offset, **bad)
    with pytest.raises(ValueError, match="start mark"):
        mark.locate_installation(replace(polar, start="wrong"))
    with pytest.raises(ValueError, match="outside"):
        replace(mark, ties=[replace(polar, epoch=T + Interval(-1))])
    with pytest.raises(ValueError, match="epoch"):
        polar.to_tie(mark.history.at(T + YEAR))
