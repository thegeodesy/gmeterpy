"""Survey identity checks independent of any adjustment."""

from dataclasses import replace

import pytest
from astropy import units as u

from gmeterpy.survey import RelativeSurvey, RelativeTraverse


def visit(rows, state="run"):
    return RelativeTraverse(rows, state, "zero tide", "Signed field book")


def test_separate_meters_and_setups(export_file, traverse):
    rows = traverse("ABA")
    one = visit(rows.reject(rows.ids[0], reason="settling").take(rows.ids[::-1]))
    second = export_file([("A", 0, 10), ("B", 1, 12)], serial="008").native
    two = visit(
        second.observations(loop="line", utc_offset=0 * u.h).assign(reason="log")
    )

    survey = RelativeSurvey([two, one], "spring")
    assert survey.meters == (one.meter, two.meter)
    assert one.state != two.state
    assert survey.points == ("A", "B")
    assert survey.setups.installation.nunique() == 5
    assert survey.setups.accepted.tolist() == [0, 1, 1, 1, 1]
    assert survey.table.id.tolist() == [*rows.ids, *two.readings.ids]
    assert survey.table.origin_utc.iloc[0] == rows.origin
    assert survey.table.decisions.iloc[0] == ((False, "settling"),)
    assert survey[one.key].readings is one.readings
    assert survey[two.key].readings.gravity.uncertainty.missing
    changed = survey.table
    changed.loc[1, "point"] = "changed"
    assert survey.table.point.iloc[1] == "B"
    with pytest.raises(KeyError):
        survey["line"]


def test_repeated_meter_state_and_clock(traverse):
    a = visit(traverse("ABA"))

    def another(label, start, state):
        data = traverse("ABA", hours=range(start, start + 3))
        return visit(replace(data, loop=label), state)

    b = another("afternoon", 4, "run")
    c = another("evening", 8, "new")
    survey = RelativeSurvey((c, b, a), "day")
    assert survey.traverses == (a, b, c)
    assert survey.meters == (a.meter,)
    assert survey.table.meter_state.nunique() == 2
    with pytest.raises(ValueError, match="after a reset"):
        RelativeSurvey(
            [a, replace(b, continuity="reset"), replace(c, continuity="run")], "day"
        )
    with pytest.raises(ValueError, match="Overlapping"):
        RelativeSurvey([a, another("overlap", 2, "run")], "day")
    with pytest.raises(ValueError, match="complete traverse"):
        visit(a.readings.take(a.readings.ids[:-1]))
    with pytest.raises(ValueError, match="Reversed"):
        visit(traverse("ABA", hours=[1, 0, 2]))


def test_duplicate_evidence(traverse):
    first = visit(traverse())
    rows = first.readings
    native = rows.source(rows.ids[0])
    for number in [1, 101]:
        copy = native.observations(loop="other", first=number, utc_offset=0 * u.h)
        with pytest.raises(ValueError, match="Reused"):
            RelativeSurvey([first, visit(copy.assign(reason="log"))], "day")

    with pytest.raises(ValueError, match="assignments"):
        visit(copy)
    with pytest.raises(ValueError, match="Duplicate traverse"):
        RelativeSurvey([first, first], "day")
    with pytest.raises(ValueError, match="at least one"):
        RelativeSurvey([], "spring")
    with pytest.raises(ValueError, match="evidence"):
        replace(first, evidence=" ")
    with pytest.raises(ValueError, match="epoch"):
        RelativeSurvey([first], " ")
