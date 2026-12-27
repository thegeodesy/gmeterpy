"""Check pooling and dependency of successive differences separately."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u

from gmeterpy.analysis import RelativeGravityModel, estimate_reading_noise
from gmeterpy.meters.scintrex import ScintrexCG6


def study(items, limit=1 * u.h):
    problem = RelativeGravityModel(
        reference="A", drift="linear", weighting="setup"
    ).bind(items, epoch="week")
    return estimate_reading_noise(problem, max_gap=limit)


def test_benchmark_and_dependence(prepared):
    a = prepared("AAABBB", [1, 2, 6, 10, 12, 14], reverse=True)
    b = prepared("AAA", [21, 24, 27], meter=ScintrexCG6)
    data = study([b, a])
    assert data.groups.dof.tolist() == [4, 2]
    assert data.groups.stderr_count.tolist() == [0, 3]
    assert_allclose(data.groups.stdev_rms_ugal, [1, 8])
    assert_allclose(data.groups.stderr_rms_ugal.iloc[1], 1)
    assert_allclose(data.groups.scatter_ugal, [np.sqrt(22 / 4), 3], atol=1e-9)
    assert_allclose(data.runs.omit_ugal[:2], [2, np.sqrt(7)])
    assert data.dates.omit_ugal.isna().all()
    diff = data.differences
    assert_allclose(diff.nominal.magnitude, [1, 4, 2, 2, 3, 3], atol=1e-8)
    cov = diff.covariance(diff).magnitude
    assert_allclose(cov, np.kron(np.eye(3), [[2, -1], [-1, 2]]))
    # Generalized sum of squares of first differences recovers the pooled value.
    d = diff.nominal.magnitude[:4]
    assert_allclose(
        d @ np.linalg.solve(cov[:4, :4], d) / 4, data.groups.scatter_ugal[0] ** 2
    )
    assert_allclose(data.lags.two_sample_ugal, np.sqrt([25 / 8, 9 / 2]))
    assert data.lags.lag_s.tolist() == [3600, 3600]
    assert_allclose(data.lags.correlation.iloc[1], 0, atol=1e-8)
    assert data.pairs.start_id.iloc[0] == a.traverse.readings.ids[-1]


def test_splits_singletons_and_dates(prepared):
    a = prepared(
        "AAAAAAAA", [0, 1, 99, 4, 6, 7, 8, 9], reject=[2], start=19, error=None
    )
    data = study([a], 60 * u.min)
    assert data.runs["count"].tolist() == [2, 2, 3]
    assert data.groups.dof.tolist() == [4]
    assert_allclose(data.dates.omit_ugal, [1, np.sqrt(1.25)])
    assert data.pairs.std_ugal.isna().all()
    assert a.traverse.readings.ids[2] not in set(data.pairs.end_id)

    tiny = study([a], 59 * u.min)
    assert tiny.differences is None and tiny.pairs.empty and tiny.lags.empty
    assert tiny.groups.scatter_ugal.isna().all()
    assert tiny.groups.dof.tolist() == [0]
    assert tiny.runs.omit_ugal.isna().all()
    with pytest.raises(ValueError, match="positive"):
        study([a], 0 * u.s)
    with pytest.raises(TypeError, match="interval"):
        study([a], 5)
    with pytest.raises(TypeError, match="design"):
        estimate_reading_noise(a, max_gap=1 * u.min)


def test_known_shift_breaks_one_run(prepared):
    from gmeterpy.analysis import InstrumentShift

    a = prepared("AAAA", [0, 2, 101, 103])
    step = InstrumentShift(a.traverse.meter, "2020-01-01T02:00Z")
    p = RelativeGravityModel(reference="A", drift="none", shifts=(step,)).bind(
        [a], epoch="test"
    )
    stats = estimate_reading_noise(p, max_gap=1 * u.h)
    assert stats.runs["count"].tolist() == [2, 2]
    assert stats.groups.duration_s.tolist() == [60]
    assert stats.groups.cadence_s.tolist() == [3600]
    assert_allclose(stats.groups.scatter_ugal, np.sqrt(2))


def test_changed_scale_and_coincident_times(prepared):
    from dataclasses import replace

    from thegeodesy.metrology import Quantity

    left = prepared("AAA", [1, 2, 4])
    right = prepared(
        "AAA", [1, 2, 4], state="two", loop="east", start=4, scale=Quantity.exact(1.01)
    )
    assert study([left, right]).groups.dof.tolist() == [2, 2]

    rows = left.traverse.readings
    table = rows.table
    table.loc[1, "utc"] = table.utc[0]
    t = replace(left.traverse, readings=replace(rows, _table=table))
    changed = replace(left, levels=replace(left.levels, traverse=t))
    stats = study([changed], limit=2 * u.h)
    assert stats.runs["count"].tolist() == [1, 2]
    assert stats.lags.lag_s.tolist() == [7200]
