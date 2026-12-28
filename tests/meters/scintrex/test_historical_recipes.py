"""Restore synthetic CG-5 and CG-6 loop recipes saved at 05583bd.

The paired files are the two reductions from the ABBA traverse in
test_shared_reading_errors_and_restored_decision, before reinstatement.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.referencing import Epoch

from gmeterpy.analysis import LoopRevision
from gmeterpy.survey import LocalOffset, RelativeSurvey, RelativeTraverse


def test_archived_loop_revisions(export_file, survey_mark):
    rows = [
        (p, i, 100 + value / 1000)
        for i, (p, value) in enumerate(zip("ABBA", [0, 19, 23, 6], strict=True))
    ]
    native = export_file(rows, use_drift=False).native
    raw = native.observations(loop="line", utc_offset=0 * u.h, uncertainty=2 * u.uGal)
    model = {"ScintrexCG-5": "cg5", "ScintrexCG-6": "cg6"}[raw.instrument]
    root = Path(__file__).parent / "data"
    before, after = [
        LoopRevision.replay(
            raw, (root / f"{model}-{step}.json").read_text(encoding="utf8")
        )
        for step in ("before", "after")
    ]

    a, b = before.fit.ties(), after.fit.ties()
    assert a.pairs == b.pairs == (("A", "B"),)
    assert before.fit.observations.accepted == raw.ids
    assert after.fit.observations.accepted == raw.ids[:-1]
    assert before.fit.observations.active_corrections == raw.active_corrections
    assert_allclose(a.gravity.nominal.m_as(u.uGal), [18], rtol=0, atol=2e-9)
    assert_allclose(b.gravity.nominal.m_as(u.uGal), [21], rtol=0, atol=2e-9)
    # Before = (-1,1,1,-1)/2, after = (-2,1,1,0)/2.
    # All four readings have independent variance 4 µGal².
    assert_allclose(a.gravity.covariance(b.gravity).m_as(u.uGal**2), [[4]], rtol=1e-13)
    change = after.compare(before)
    assert_allclose(change.covariance().m_as(u.uGal**2), [[2]], rtol=1e-13)

    # A rejection in the last setup leaves the physical return leg in place.
    mark = survey_mark()
    tie = LocalOffset(
        mark.id,
        "B-bolt",
        [30, 0, 0] * u.m,
        mark.history.segments[0].start,
        "field book",
    )
    marks = {"A": mark, "B": replace(mark, station="B", ties=[tie])}
    epoch = Epoch.from_iso("2020-01-01", scale="utc")
    d = 6371000 * np.arctan2(30, 6371000)
    for recipe, last in ((before, 1), (after, 0)):
        traverse = RelativeTraverse(recipe.fit.observations, "run", "zero tide", "log")
        route = RelativeSurvey([traverse], "day").route_geometry(marks, epoch=epoch)
        assert route.accepted.tolist() == [1, 2, last]
        assert_allclose(route.cumulative_m, [0, d, 2 * d], atol=1e-9, rtol=0)
        assert_allclose(route.azimuth_deg.iloc[1:], [90, -90], atol=1e-12, rtol=0)
