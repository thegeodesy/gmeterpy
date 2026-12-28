"""Directed ties and their shared scale after network replay."""

import numpy as np
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.analysis import NetworkRevision, RelativeGravityModel
from gmeterpy.meters.scintrex import ScintrexCG5, ScintrexCG6


def test_two_meters_share_scale_across_directed_ties(prepared):
    scale = Quantity(1.0, uncertainty=0.001, name="scale")
    west = prepared("AB", [0, 10], meter=ScintrexCG5, scale=scale, offset=0)
    east = prepared(
        "BC",
        [0, -20],
        meter=ScintrexCG6,
        scale=scale,
        loop="east",
        error=2 * u.uGal,
        offset=0,
    )
    model = RelativeGravityModel(reference="A", drift="none", weighting="covariance")
    revision = NetworkRevision.start(
        [west, east], epoch="day", model=model, reason="line"
    )
    ids = {row for t in (west, east) for row in t.traverse.readings.ids}

    restored = NetworkRevision.replay([east, west], revision.recipe())
    inputs = restored.fit.problem.traverses
    assert len(ids) == 4
    assert {row for t in inputs for row in t.traverse.readings.accepted} == ids
    assert {t.traverse.meter: t.traverse.readings.accepted for t in inputs} == {
        t.traverse.meter: t.traverse.readings.accepted for t in (west, east)
    }
    assert all(t.levels.height.nominal == 0.2 * u.m for t in inputs)
    assert all(t.levels.height_datum == "mark" for t in inputs)
    pairs = [("A", "B"), ("B", "C"), ("C", "A")]
    ties = restored.fit.ties(pairs)

    # Each leg uses two independent readings. Its signed scale sensitivity
    # equals the leg itself. The closing leg is minus the sum of both legs.
    legs = np.array([10, -20])
    design = np.array([[1, 0], [0, 1], [-1, -1]])
    expected = design @ legs
    noise = design @ np.diag([2, 8]) @ design.T
    covariance = noise + 1e-6 * np.outer(expected, expected)

    assert ties.pairs == tuple(pairs)
    # Allow for mGal conversion in the native exports and adjustment.
    assert_allclose(ties.gravity.nominal.m_as(u.uGal), expected, rtol=0, atol=1e-9)
    assert_allclose(ties.covariance().m_as(u.uGal**2), covariance, rtol=0, atol=2e-12)
    cross = ties.gravity.covariance(scale).m_as(u.uGal)
    assert_allclose(cross, expected * 1e-6, rtol=0, atol=2e-15)
