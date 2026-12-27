"""Installation review controls for raw and mixed networks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u

from gmeterpy.analysis import (
    NetworkDiagnostics,
    RelativeGravityModel,
    RelativeTieBlock,
    fit_calibrated_traverse,
)
from gmeterpy.meters.scintrex import ScintrexCG6


def test_installations(prepared):
    left = prepared("AAABABA", [0, 30, 2, 11, 4, 90, 6], reject=[1, 5], reverse=True)
    right = prepared("ABBA", [100, 112, 110, 100], meter=ScintrexCG6)
    fit = RelativeGravityModel(reference="A", drift="none").adjust(
        [right, left], epoch="test"
    )
    before = fit.table
    review = fit.diagnostics()

    assert isinstance(review, NetworkDiagnostics)
    assert review.meters.accepted.tolist() == [5, 4]
    assert review.traverses.excluded.tolist() == [2, 0]
    assert review.setups.accepted.tolist() == [2, 1, 1, 0, 1, 1, 2, 1]
    assert review.repeatability.installations.tolist() == [3, 1, 2, 1]
    assert review.setups.max_gap_s[0] == 3600
    assert review.setups.max_accepted_gap_s[0] == 7200
    assert np.isnan(review.setups.mean_residual_ugal[3])
    assert np.isnan(review.setups.residual_scatter_ugal[1])
    assert review.readings.loc[~review.readings.accepted].residual_ugal.isna().all()
    assert_allclose(
        review.repeatability.scatter_ugal[0], np.std([1, 4, 6], ddof=1), atol=1e-9
    )
    assert_allclose(review.setups.residual_scatter_ugal[0], np.sqrt(2), atol=1e-9)

    # Independent projection, unit variance for every reading.
    x = fit.problem.matrix
    residual = np.eye(9) - x @ np.linalg.pinv(x)
    average = np.zeros((7, 9))
    average[[0, 0, 1, 2, 3, 4, 5, 5, 6], np.arange(9)] = [
        0.5,
        0.5,
        1,
        1,
        1,
        1,
        0.5,
        0.5,
        1,
    ]
    means = review.setup_residuals
    assert_allclose(
        means.covariance(means).magnitude, average @ residual @ average.T, atol=1e-13
    )
    assert_allclose(
        means.nominal.magnitude, review.setups.mean_residual_ugal.dropna(), atol=1e-12
    )
    review.readings.loc[0, "point"] = "different"
    assert fit.table.equals(before)


def test_mixed_and_missing(prepared):
    a = prepared("ABBA", [0, 10, 12, 0], error=None)
    fit = RelativeGravityModel(reference="A", drift="none", weighting="equal").adjust(
        [a], epoch="e"
    )
    assert fit.diagnostics().setups.mean_residual_std_ugal.isna().all()

    b = prepared("ABA", [1, 9, 0], meter=ScintrexCG6, error=2 * u.uGal)
    block = RelativeTieBlock.from_loop(
        fit_calibrated_traverse(b, drift="none").ties(), name="second", epoch="e"
    )
    model = RelativeGravityModel(reference="A", drift="none", weighting="covariance")
    raw = prepared("ABA", [0, 10, 0])
    mixed = model.adjust([raw], ties=[block], epoch="e").diagnostics()
    assert mixed.ties.block.tolist() == ["second"]
    assert mixed.meters.recorded.tolist() == [3]
    assert len(mixed.setups) == 3
    with pytest.raises(ValueError, match="individual"):
        model.adjust(ties=[block], epoch="e").diagnostics()
