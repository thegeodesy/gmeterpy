"""Read a pre-migration scientific archive through the current public API.

The synthetic version 4 fixture was saved by revision.save for visit A
of repeated_campaign at commit 05583bd. Keep the original bytes to test
the old unit spellings, source identities and stored fitted trajectories.
"""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.metrology import SourceRegistry

from gmeterpy.meters.gabl import GABLRevision


def test_fitted_archive_and_independent_save(tmp_path):
    source = Path(__file__).parent / "data" / "visit.gabl"
    original = source.read_bytes()
    registry = SourceRegistry()
    visit = GABLRevision.load(source, sources=registry)
    rows = visit.drop_contributions

    assert len(rows) == 60
    assert tuple(rows.accepted) == tuple(k[2] != 2 for k in rows.id)
    assert rows.accepted.sum() == 48
    assert (rows.weight[~rows.accepted] == 0).all()
    assert_allclose(rows.weight.sum(), 1, rtol=0, atol=5e-16)
    assert_allclose(rows.c_height, -300 * (1.3 - rows.h_eff), rtol=0, atol=1e-13)
    corrected = (
        rows.g + rows.c_polar + rows.c_atm + rows.c_vac + rows.c_dop + rows.c_height
    )
    expected = 980999923.9884639
    # Allow a handful of spacings at absolute gravity for the weighted sum.
    assert_allclose(
        rows.weight @ corrected, expected, rtol=0, atol=8 * np.spacing(expected)
    )
    assert float(visit.gravity.m_as(u.uGal)) == expected
    replay = visit.replay()
    assert replay.matches, replay.differences

    current = tmp_path / "current.gabl"
    visit.save(current)
    restored = GABLRevision.load(current, sources=registry)
    assert restored.record.id == visit.record.id
    assert restored.acquisition.observation_ids == visit.acquisition.observation_ids
    assert current.read_bytes() != original
    assert source.read_bytes() == original

    a, b = visit.estimate().gravity, restored.estimate().gravity
    assert_allclose(
        a.covariance(b).m_as(u.uGal**2), 4.011206689394738, rtol=0, atol=2e-14
    )
    assert (a - b).uncertainty.std.magnitude == 0


def test_historical_visit_at_tied_mark_after_relocation(tmp_path, survey_mark):
    from dataclasses import replace

    from thegeodesy.data.records import load_record, save_record

    from gmeterpy.analysis import AbsoluteOccupation
    from gmeterpy.io import occupation_record, replay_marks
    from gmeterpy.survey import LocalOffset

    source = Path(__file__).parent / "data" / "visit.gabl"
    original = source.read_bytes()
    revision = GABLRevision.load(source)
    visit = AbsoluteOccupation.from_gabl(
        revision,
        point="bolt",
        instrument="G1",
        tide_system="zero tide",
        correction_basis="test",
    )
    base = survey_mark("reference")
    offset = LocalOffset(
        base.id,
        "A-mark",
        [0, 0, -2] * u.m,
        base.history.segments[0].start,
        "log",
        "NED",
    )
    mark = replace(base, station="A", ties=[offset])

    save_record(tmp_path / "record", occupation_record({"A": visit}, {"A": mark}))
    record = load_record((tmp_path / "record").rename(tmp_path / "moved"))
    restored = replay_marks(record)["A"]

    assert source.read_bytes() == original
    assert record["observations"].values.nominal.m_as(u.uGal)[0] == 980999923.9884639
    assert (
        tuple(d["id"] for d in record["evidence"]["A"]["drops"])
        == visit.observation_ids
    )
    assert sum(d["accepted"] for d in record["evidence"]["A"]["drops"]) == 48
    # Apply the 2 m tie and 1.3 m reporting height once to the mark.
    report = visit.locate(restored).site.position
    assert_allclose(report.xyz.nominal.m_as(u.m), [6371003.3, 0, 0], atol=1e-9, rtol=0)
    assert restored.ties[0].reference == "log"
