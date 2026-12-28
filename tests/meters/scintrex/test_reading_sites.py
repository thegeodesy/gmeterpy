"""One physical position for every reading, independent of table order."""

from dataclasses import replace

import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

from gmeterpy.analysis import transfer_traverse
from gmeterpy.meters.scintrex import ScintrexCG5, ScintrexCG6
from gmeterpy.models import VerticalGravityProfile
from gmeterpy.survey import LocalOffset


@pytest.mark.parametrize("meter", [ScintrexCG5, ScintrexCG6])
def test_reading_sites_and_reoccupied_setups(prepared, survey_mark, meter):
    visit = prepared("AABA", [1, 2, 3, 4], meter=meter, reject=[1], reverse=True)
    marks = {"A": survey_mark(), "B": survey_mark("B", x=6371010)}
    profiles = {
        p: VerticalGravityProfile(
            station=p,
            height_datum="mark",
            coefficients=(0, -300),
            height_range=(0, 2),
        )
        for p in marks
    }
    levels = transfer_traverse(
        visit.traverse,
        heights={1: 25 * u.cm, 2: 30 * u.cm, 3: 20 * u.cm},
        profiles=profiles,
        height=20 * u.cm,
        height_datum="mark",
    )

    rows = levels.locate(marks)

    assert tuple(row.id for row in rows) == visit.traverse.readings.ids
    assert [row.accepted for row in rows] == [True, True, False, True]
    assert [row.installation for row in rows] == [
        (*visit.traverse.key, k) for k in [3, 2, 1, 1]
    ]
    t = Epoch.from_iso("2020-01-01", scale="utc")
    assert [int((row.report.site.position.epoch - t).nanoseconds) for row in rows] == [
        hour * 3600 * 10**9 for hour in (3, 2, 1, 0)
    ]
    x = [row.sensor.site.position.xyz.nominal.m_as(u.m)[0] for row in rows]
    assert_allclose(
        x, [6371000.2, 6371010.3, 6371000.25, 6371000.25], rtol=0, atol=1e-9
    )
    assert_allclose(levels.correction.nominal.m_as(u.uGal), [0, 30, 15, 15], atol=1e-12)


def test_unresolved_mark_and_setup_break(prepared, survey_mark):
    levels = prepared("AAB", [0, 1, 2]).levels
    with pytest.raises(TypeError, match="mapping"):
        levels.locate([])
    mark = survey_mark()
    boundary = Epoch.from_iso("2020-01-01T00:30:00", scale="utc")
    for marks, problem in [
        ({"A": mark}, "datum"),
        ({"A": mark, "B": mark}, "distinct"),
        ({"A": mark, "B": survey_mark("B", frame="other")}, "frame"),
        ({"A": survey_mark(change=boundary), "B": survey_mark("B")}, "single station"),
    ]:
        with pytest.raises(ValueError, match=problem):
            levels.locate(marks)


@pytest.mark.parametrize("meter", [ScintrexCG5, ScintrexCG6])
def test_tied_sensor_uses_normal_at_displaced_bolt(prepared, survey_mark, meter):
    setup = prepared("AA", [1, 2], meter=meter)
    base = survey_mark("source")
    offset = LocalOffset(
        base.id, "A-bolt", [10, 0, 2] * u.m, base.history.segments[0].start, "log"
    )
    mark = replace(base, station="A", ties=(offset,))

    rows = setup.levels.locate({"A": mark})

    # On a sphere the bolt normal is radial. A horizontal tie changes
    # the sensor's Y coordinate even for a purely vertical installation.
    r = (6371002**2 + 10**2) ** 0.5
    for row in rows:
        xyz = row.sensor.site.position.xyz.nominal.m_as(u.m)
        assert_allclose(
            xyz, [6371002 * (1 + 0.2 / r), 10 * (1 + 0.2 / r), 0], rtol=5e-16
        )


def test_sensor_and_target_share_height_sources(prepared, survey_mark):
    visit = prepared("AAA", [1, 2, 3], starts=[2])
    sensor = Quantity(250 * u.mm, uncertainty=1)
    target = Quantity(200 * u.mm, uncertainty=1)
    profile = VerticalGravityProfile(
        (0, -300), station="A", height_datum="mark", height_range=(0, 2)
    )
    levels = transfer_traverse(
        visit.traverse,
        heights={1: sensor, 2: target},
        profiles={"A": profile},
        height=target,
        height_datum="mark",
    )

    rows = levels.locate({"A": survey_mark()})
    sensor_x = rows[0].sensor.site.position.xyz[0]
    report_x = rows[0].report.site.position.xyz[0]

    # At the equator the outward normal is +X. The transfer is
    # -0.3 µGal/mm times (target - sensor), zero for a shared level.
    for x, expected in [(sensor_x, 0.3), (report_x, -0.3)]:
        cross = levels.correction.covariance(x).m_as(u.uGal * u.mm)
        assert_allclose(cross, [expected, expected, 0], rtol=1e-14, atol=1e-16)
