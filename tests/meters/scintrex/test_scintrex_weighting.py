"""Installation weight totals and synthetic duration sensitivity."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from gmeterpy.analysis import NetworkRevision, RelativeGravityModel
from gmeterpy.meters.scintrex import ScintrexCG5, ScintrexCG6


@pytest.mark.parametrize("n,m,equal", [(8, 32, 12.4), (32, 8, 10.6), (8, 8, 11.5)])
def test_unequal_duration(prepared, n, m, equal):
    def loop(count, meter, difference):
        points = "".join(p * count for p in "ABBA")
        # Two independent occupations at B. The slopes and zeros are nuisance terms.
        values = [difference * (p == "B") + i / 2 for i, p in enumerate(points)]
        return prepared(
            points, values, meter=meter, starts=[2 * count], error=None, reverse=True
        )

    items = [loop(n, ScintrexCG5, 10), loop(m, ScintrexCG6, 13)]
    model = RelativeGravityModel(reference="A", drift="linear", weighting="setup")
    design = model.bind(items, epoch="test")
    preview = design.weighting()
    assert preview.provisional.all() and not preview.override.any()
    assert_allclose(preview.total, 1)
    assert_allclose(preview.weight, [1 / n] * (4 * n) + [1 / m] * (4 * m))
    assert preview.id.tolist() == design.table.id.tolist()
    assert_allclose(np.diag(design.working_covariance()), 1 / preview.weight)

    base = NetworkRevision.start(
        items, model=model, epoch="test", reason="Comparable setups"
    )
    trial = base.revise(model=replace(model, weighting="equal"), reason="Sensitivity")
    assert base.fit.chi_square is None
    assert base.fit.parameter("gravity", "B").uncertainty.missing
    assert_allclose(
        base.fit.parameter("gravity", "B").nominal.magnitude, 11.5, atol=1e-8, rtol=0
    )
    assert_allclose(
        trial.compare(base).table.change_ugal, equal - 11.5, atol=1e-8, rtol=0
    )
    assert base.fit.problem.weighting().equals(preview)


def test_selection_and_override(prepared):
    item = prepared("AAABBA", [10, 11, 12, 20, 21, 10], starts=[2])
    first = (*item.traverse.key, 1)
    model = RelativeGravityModel(
        reference="A", drift="none", weighting="setup", setup_weights=[(first, 3.0)]
    )
    base = NetworkRevision.start([item], model=model, epoch="t", reason="Trial")
    w = base.fit.problem.weighting()
    assert_allclose(w.weight, [1.5, 1.5, 1, 0.5, 0.5, 1])
    assert w.override.tolist() == [True, True, False, False, False, False]
    single = base.revise(reject=w.id[0], reason="unstable")
    assert_allclose(single.fit.problem.weighting().weight, [3, 1, 0.5, 0.5, 1])
    empty = single.revise(reject=w.id[1], reason="test")
    assert not empty.fit.problem.weighting().override.any()
    restored = NetworkRevision.replay(
        [item], empty.revise(accept=w.id[:2], reason="restore").recipe()
    )
    assert restored.fit.problem.weighting().equals(w)
    assert_allclose(restored.compare(base).covariance().magnitude, 0, atol=1e-20)

    for bad in (0, -1, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="positive"):
            replace(model, setup_weights=[(first, bad)])
    with pytest.raises(ValueError, match="distinct"):
        replace(model, setup_weights=model.setup_weights * 2)
    with pytest.raises(ValueError, match="setup mode"):
        replace(model, weighting="equal")
    with pytest.raises(ValueError, match="Unknown installation"):
        replace(model, setup_weights=[((*item.traverse.key, 9), 1)]).bind(
            [item], epoch="t"
        )

    reading = replace(model, weighting="reading", setup_weights=()).bind(
        [item], epoch="t"
    )
    assert_allclose(reading.weighting().weight, 1)
    full = replace(reading.model, weighting="covariance").bind([item], epoch="t")
    assert "weight" not in full.weighting()
    assert_allclose(full.working_covariance(), np.eye(6))
