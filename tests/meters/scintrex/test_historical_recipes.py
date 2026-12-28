"""Restore synthetic CG-5 and CG-6 loop recipes saved at 05583bd.

The paired files are the two reductions from the ABBA traverse in
test_shared_reading_errors_and_restored_decision, before reinstatement.
"""

from pathlib import Path

from numpy.testing import assert_allclose
from thegeodesy import u

from gmeterpy.analysis import LoopRevision


def test_archived_loop_revisions(export_file):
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
