"""Instrument locations and measured ties at their actual epochs."""

from dataclasses import replace
from unittest.mock import patch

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


def _mark(xyz, velocity=None, epoch=T):
    point = Position(xyz, E, "F", epoch)
    if velocity is None:
        velocity = [0, 0, 0] * u.m / u.year
    segment = StationSegment(
        Site("origin", point), velocity, epoch, epoch + YEAR + YEAR + YEAR, "solution"
    )
    return SurveyMark("A", "bolt", "mark", StationHistory([segment]))


@pytest.fixture(params=["NED", "XYZ"])
def moving_station(request):
    velocity = Quantity([0, 75, 0] * u.m / u.year, uncertainty=[0, 1, 0])
    mark = _mark([100, 0, 0] * u.m, velocity)
    segment = mark.history.segments[0]
    change = segment.end
    point = Position([150, 0, 0] * u.m, E, "F", change)
    later = StationSegment(
        Site("origin", point), velocity, change, change + YEAR + YEAR, "revised"
    )
    history = StationHistory([segment, later])
    first = LocalOffset("origin", "bolt", [0, 0, 500] * u.cm, T + YEAR, "field 3")
    if request.param == "NED":
        second = LocalOffset(
            "origin", "bolt", [1, 0, -3] * u.m, change, "field 4", "NED"
        )
    else:
        second = LocalTie(
            "origin", "bolt", [300, 0, 100] * u.cm, E, "F", change, "field 4"
        )
    return replace(mark, history=history), velocity, first, second


def test_tilt_at_measurement_is_applied_once_before_station_motion(moving_station):
    mark, velocity, first, second = moving_station
    tied = replace(mark, ties=[first, second])

    # At measurement the horizontal radius is 125 and the normal
    # has direction (4,3,0)/5. At reporting the station has moved on.
    assert isinstance(tied.ties, tuple)
    assert all(isinstance(tie, LocalTie) for tie in tied.ties)
    assert_allclose(tied.ties[0].delta.nominal.m_as(u.m), [4, 3, 0], rtol=1e-15)
    assert_allclose(tied.ties[1].delta.nominal.m_as(u.m), [3, 0, 1], rtol=1e-15)
    target = tied.locate(T + YEAR + YEAR, 0 * u.m, point="report").site.position
    assert_allclose(target.xyz.nominal.m_as(u.m), [104, 153, 0], rtol=1e-15)
    # The derivative of the normal is (I - n n.T) / radius.
    expected = np.array([0, 2, 0]) + 5 / 125 * np.array([-0.48, 0.64, 0])
    signed = target.xyz.covariance(velocity[1]).m_as(u.m**2 / u.year)
    assert_allclose(signed.ravel(), expected, rtol=2e-15, atol=0)


def test_measured_ties_across_station_break(moving_station):
    mark, velocity, first, second = moving_station
    change = second.epoch
    tied = replace(mark, ties=(first, second))

    assert tied.id == "bolt"
    for source, target in zip(
        mark.history.segments, tied.solution.segments, strict=True
    ):
        assert (target.start, target.end) == (source.start, source.end)
        assert target.site.position.epoch == source.site.position.epoch
        assert target.site.position.frame == source.site.position.frame
        assert target.reference == source.reference
    for measured, tie in zip((first, second), tied.ties, strict=True):
        assert (tie.epoch, tie.reference) == (measured.epoch, measured.reference)
        assert tie.delta.nominal.units == u.m
        if isinstance(measured, LocalTie):
            assert tie is measured

    # Before the step the measured normal contributes to the velocity response.
    # At the new coordinate epoch only subsequent motion contributes.
    year_ns = int(YEAR.nanoseconds)
    ns_in_years = 1 / year_ns
    before = 3 - ns_in_years
    prior = np.array([0, before, 0]) + 5 / 125 * np.array([-0.48, 0.64, 0])
    cases = [
        (-1, "solution", [104, 3 + 75 * before, 0], prior),
        (0, "revised", [153, 0, 1], [0, 0, 0]),
        (1, "revised", [153, 75 * ns_in_years, 1], [0, ns_in_years, 0]),
        (year_ns, "revised", [153, 75, 1], [0, 1, 0]),
    ]
    for dt, reference, expected, response in cases:
        location = tied.locate(change + Interval(dt), 0 * u.m, point="report")
        assert location.reference == reference
        xyz = location.origin.position.xyz
        assert_allclose(xyz.nominal.m_as(u.m), expected, rtol=1e-15, atol=0)
        signed = xyz.covariance(velocity[1]).m_as(u.m**2 / u.year)
        assert_allclose(signed.ravel(), response, rtol=2e-15, atol=0)


def test_only_measured_ties_use_the_transferred_history(moving_station):
    mark, _, first, second = moving_station
    with patch.object(StationHistory, "apply_ties", autospec=True) as apply:
        untied = replace(mark, ties=[])
        assert untied.solution is mark.history
        apply.assert_not_called()

        tied = replace(mark, ties=[first, second])
        apply.assert_called_once_with(mark.history, tied.ties, common_motion=True)
        assert tied.solution is apply.return_value


def test_ties_must_match_their_segments(moving_station):
    mark, _, first, second = moving_station
    with pytest.raises(TypeError, match="Supply the local ties in segment order"):
        replace(mark, ties=iter([first, second]))
    message = "^Supply one measured local tie per segment$"
    for ties in [(first,), (first, object())]:
        with pytest.raises(ValueError, match=message):
            replace(mark, ties=ties)
    with pytest.raises(ValueError, match="outside"):
        replace(mark, ties=(second, first))
    with pytest.raises(ValueError, match="outside"):
        replace(mark, ties=(first, replace(second, epoch=second.epoch + Interval(-1))))
    with pytest.raises(ValueError, match="Wrong start mark"):
        replace(mark, ties=(first, replace(second, start="other")))


def test_station_and_measurement_epochs_must_be_scalar_utc():
    with pytest.raises(ValueError, match="Station solutions must use UTC"):
        _mark([100, 0, 0] * u.m, epoch=T.to_scale("tt"))
    epochs = Epoch.from_iso(["2020-01-01"], scale="utc")
    with pytest.raises(ValueError, match="scalar UTC measurement epoch"):
        LocalOffset("origin", "bolt", [0, 0, 1] * u.m, epochs, "field 3")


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
