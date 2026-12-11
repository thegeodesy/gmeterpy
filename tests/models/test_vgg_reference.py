"""Independent reference calculations for floating vertical gravity fits."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gmeterpy import units as u
from gmeterpy.models.vgg import FloatingGravityFit


def test_makinen_centered_level_solution():
    # Mäkinen (2010), Table 1. Independently reconstruct levels by hand,
    # eliminating each set's offset by subtracting its column means.
    levels = [
        ([0.047, 0.982], [0, -398.0]),
        ([0.047, 0.982], [0, -396.4]),
        ([0.047, 0.982], [0, -402.1]),
        ([0.049, 0.788, 1.311], [0, -312.9, -527.0]),
        ([0.049, 0.788, 1.311], [0, -311.5, -524.0]),
    ]
    blocks = []
    for heights, gravity in levels:
        block = np.column_stack([heights, np.square(heights), gravity])
        blocks.append(block - block.mean(axis=0))
    matrix = np.vstack(blocks)
    x, y = matrix[:, :2], matrix[:, 2]
    normal = x.T @ x
    beta = np.linalg.solve(normal, x.T @ y)
    variance = np.sum((y - x @ beta) ** 2) / (12 - 5 - 2)
    covariance = variance * np.linalg.inv(normal)

    data = pd.read_csv(
        Path(__file__).parents[2] / "examples/vgfit/makinen2010_table1.csv"
    )
    fit = FloatingGravityFit(2).fit(
        data.lower_height_m.to_numpy() * u.m,
        data.upper_height_m.to_numpy() * u.m,
        data.gravity_difference_ugal.to_numpy() * u.uGal,
        set_id=data.set_id,
        campaign_id=data.campaign_id,
    )
    model = fit.fitted_model
    np.testing.assert_allclose(model.coefficients[1:], beta, rtol=1e-11)
    np.testing.assert_allclose(model.covariance[1:, 1:], covariance, rtol=1e-11)
    assert fit.s0 == pytest.approx(np.sqrt(variance))
    assert fit.degrees_of_freedom == 5
    for start, end in [(1.2, 0.05), (0.71, 0), (0.25, 1.01)]:
        contrast = np.array([end - start, end**2 - start**2])
        value, sigma = model.gravity_difference(start * u.m, end * u.m)
        assert value.to_value(u.uGal) == pytest.approx(contrast @ beta)
        assert sigma.to_value(u.uGal) == pytest.approx(
            np.sqrt(contrast @ covariance @ contrast)
        )
    slope, uncertainty = model.gradient(0.71 * u.m)
    derivative = np.array([1.0, 1.42])
    assert slope.to_value(u.uGal / u.m) == pytest.approx(derivative @ beta)
    assert uncertainty.to_value(u.uGal / u.m) == pytest.approx(
        np.sqrt(derivative @ covariance @ derivative)
    )


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize(
    "height_unit,gravity_unit", [(u.m, u.uGal), (u.mm, u.mGal), (u.cm, u.uGal)]
)
def test_exact_field_redundancy_and_units(degree, height_unit, gravity_unit):
    heights = np.array([0.0, 0.25, 0.75, 1.25])
    expected = np.array([0.0, -303.0, 7.5])[: degree + 1]
    gravity = -303 * heights + (7.5 * heights**2 if degree == 2 else 0)
    # Both campaigns reuse the same local set number. Include a loop,
    # a reversed tie, and a repeated tie in the second campaign.
    starts = np.array([0, 1, 2, 0, 0, 0, 1, 3, 0])
    ends = np.array([1, 2, 3, 1, 2, 3, 2, 0, 1])
    fitter = FloatingGravityFit(degree)
    prepared = fitter.prepare_ties(
        (heights[starts] * u.m).to(height_unit),
        (heights[ends] * u.m).to(height_unit),
        ((gravity[ends] - gravity[starts]) * u.uGal).to(gravity_unit),
        set_id=[1] * 9,
        campaign_id=["A"] * 3 + ["B"] * 6,
    )
    assert prepared.independent_differences == 6
    fit, checks, held = fitter.fit_with_omissions(prepared)
    assert fit.degrees_of_freedom == 6 - degree
    np.testing.assert_allclose(fit.fitted_model.coefficients, expected, atol=1e-10)
    np.testing.assert_allclose(held.prediction_error, 0, atol=1e-10)
    assert set(checks.omitted_set_id) == {"A/1", "B/1"}
    assert prepared.without_set("B/1").independent_differences == 3
    assert len(prepared.ties) == 9


def test_near_singular_heights_do_not_produce_an_unidentifiable_fit():
    heights = np.array([1.0, 1.0 + 1e-9, 1.0 + 2e-9, 1.0 + 3e-9])
    with pytest.raises(ValueError, match="cannot identify"):
        FloatingGravityFit(2).fit(
            np.ones(3) * u.m,
            heights[1:] * u.m,
            (-300 * (heights[1:] - 1)) * u.uGal,
            set_id=[1] * 3,
        )
