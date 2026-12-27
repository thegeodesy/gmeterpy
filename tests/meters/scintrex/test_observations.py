"""Relative row identity, source dependence and UTC after field review."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from thegeodesy import u

from gmeterpy.survey import RelativeObservations

ROWS = [("01", 0, 10), ("01", 0, 10), ("02", 1, 11), ("01", 2, 10)]
LOOP = dict(loop="west", utc_offset=2 * u.h)


def test_split_files_and_source_lines(export_file):
    def read(rows, first, errors):
        return export_file(rows, offset=-2).native.observations(
            **LOOP, first=first, uncertainty=errors * u.uGal
        )

    whole = read(ROWS, 1, [1, 2, 3, 4])
    early = read(ROWS[:2], 1, [1, 2])
    late = read(ROWS[2:], 3, [3, 4])

    joined = RelativeObservations.combine([late, early])
    assert joined.ids == whole.ids == joined.accepted
    assert len(set(joined.ids)) == 4
    assert joined.table.number.tolist() == [1, 2, 3, 4]
    assert joined.serial == "007"
    assert joined.origin == pd.Timestamp("2019-12-31 22:00:00+00:00")
    assert joined.table.utc.tolist() == whole.table.utc.tolist()
    assert joined.table.source.nunique() == 2
    for row in joined.table.itertuples():
        assert row.sid in joined.source(row.id).lines[row.source_line - 1].split()
    assert_array_equal(
        joined.gravity.nominal.m_as(u.mGal), whole.gravity.nominal.m_as(u.mGal)
    )
    assert_allclose(
        joined.gravity.uncertainty.std.m_as(u.uGal), [1, 2, 3, 4], rtol=1e-14
    )


def test_reorder_with_reasons_and_common_sources(export_file):
    baseline = export_file(ROWS).native.observations(**LOOP, uncertainty=0.001 * u.mGal)
    first, second, third, last = baseline.ids
    trial = baseline.reject(first, reason="settling")
    a = trial.take([third, second])
    b = trial.take([last, first])
    assert a.origin == baseline.origin
    assert a.ids == (third, second)
    assert a.table.number.tolist() == [3, 2]

    joined = RelativeObservations.combine([b, a])
    restored = joined.accept(first, reason="reviewed start")
    assert joined.accepted == (second, third, last)
    assert baseline.accepted == restored.accepted == baseline.ids
    assert restored.table.decisions.iloc[0] == (
        (False, "settling"),
        (True, "reviewed start"),
    )
    assert trial.table.decisions.iloc[0] == ((False, "settling"),)
    assert_array_equal(
        (baseline.gravity - restored.gravity).uncertainty.std.magnitude, np.zeros(4)
    )
    assert_allclose(
        a.gravity.covariance(baseline.gravity).m_as(u.uGal**2),
        np.eye(4)[[2, 1]],
        rtol=1e-14,
    )


def test_conflicts_are_atomic(export_file):
    native = export_file(ROWS).native
    survey = native.observations(**LOOP)
    first = survey.ids[0]
    assert survey.gravity.uncertainty.missing
    trial = survey.reject(first, reason="tilt")
    with pytest.raises(ValueError, match="already"):
        trial.reject(survey.ids, reason="another test")
    with pytest.raises(ValueError, match="reason"):
        trial.accept(first, reason=" ")
    with pytest.raises(ValueError, match="distinct"):
        trial.take([first, first])
    with pytest.raises(KeyError, match="Unknown"):
        trial.reject(["missing"], reason="test")
    assert trial.accepted == survey.ids[1:]
    with pytest.raises(ValueError, match="Overlapping"):
        RelativeObservations.combine([trial, survey])
    with pytest.raises(ValueError, match="reused"):
        RelativeObservations.combine([trial, native.observations(**LOOP, first=5)])
    for other in [
        native.observations(loop="another", utc_offset=0 * u.s),
        export_file(ROWS, use_tide=False).native.observations(**LOOP),
        export_file(ROWS, serial="012").native.observations(**LOOP),
    ]:
        with pytest.raises(ValueError, match="Incompatible"):
            RelativeObservations.combine([trial, other])
    with pytest.raises(ValueError, match="fragments"):
        RelativeObservations.combine([])


@pytest.mark.parametrize(
    "edit",
    [
        {"utc_offset": 0},
        {"utc_offset": np.nan * u.h},
        {"utc_offset": 1 * u.m},
        {"first": 0},
        {"first": True},
        {"serial": "X"},
        {"loop": ""},
        {"uncertainty": 1},
        {"uncertainty": -1 * u.mGal},
    ],
)
def test_explicit_origin_and_units(export_file, edit):
    with pytest.raises(ValueError):
        export_file(ROWS).native.observations(**(LOOP | edit))


def test_disjoint_fragments_of_one_source_need_one_interpretation(export_file):
    def read(value, **changes):
        native = export_file(ROWS, corrections={"bias": (value, {})}).native
        return native.observations(**(LOOP | changes))

    base = read(1.0)
    early = base.take(base.ids[:2])
    for candidate in (read(2.0), read(1.0, utc_offset=1 * u.h), read(1.0, first=10)):
        late = candidate.take(candidate.ids[2:])
        for parts in ([early, late], [late, early]):
            with pytest.raises(ValueError, match="one source"):
                RelativeObservations.combine(parts)
    same = read(1.0, utc_offset=120 * u.min)
    assert (
        RelativeObservations.combine([early, same.take(same.ids[2:])]).ids == base.ids
    )
