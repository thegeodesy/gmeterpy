"""Independent controls for vertical gravity over fixed height intervals."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u

from gmeterpy.analysis import fit_vertical_survey
from gmeterpy.io import read_vertical_ties


@pytest.fixture
def sochi_fit():
    rows = read_vertical_ties(Path(__file__).parents[3] / "examples/vgfit/sochi.csv")
    return fit_vertical_survey(rows, station="Sochi", height_datum="mark")


@pytest.fixture
def quadratic():
    # g(h) - g(0) = -300 h + 12 h² in µGal, h in m. Independent 1 µGal
    # errors on the two half-metre increments imply correlated coefficients.
    ties = pd.DataFrame(
        dict(
            runn=[1, 2], level_1=[0, 500], level_2=[500, 1000], delta_g=[-147.0, -141.0]
        )
    )
    return fit_vertical_survey(
        ties, station="A", height_datum="mark", tie_covariance=pd.DataFrame(np.eye(2))
    )


def test_midpoint_and_secant_reference(quadratic):
    # The chord through (0,0) and (1,-288) lies 3 µGal above the midpoint.
    first = quadratic.difference(0 * u.m, 50 * u.cm)
    whole = quadratic.difference(0 * u.m, 1 * u.m)
    departure = first - whole / 2
    # Half the difference of two independent unit errors has variance 1/2.
    assert_allclose(
        [departure.nominal.magnitude, departure.uncertainty.std.magnitude],
        [-3, np.sqrt(0.5)],
        atol=1e-10,
        rtol=0,
    )
    assert_allclose(
        quadratic.profile.gradient([0, 0.5, 1]), [-300, -288, -276], atol=1e-10, rtol=0
    )


def test_sochi_grid_reference(sochi_fit):
    # Independent sampled search over 1001 heights. Check the historical
    # maxima to their printed 0.001 µGal precision, allowing one grid
    # interval (1.035 mm) for the maximising height.
    heights = np.linspace(0.258, 1.293, 1001)
    covariance = sochi_fit.amplitudes.covariance(sochi_fit.amplitudes).magnitude
    basis = np.column_stack([heights, heights**2])

    def uncertainty(destination):
        d = basis - [destination, destination**2]
        return np.sqrt(np.sum((d @ covariance) * d, axis=1))

    values = np.array([uncertainty(h) for h in heights])
    i, j = np.unravel_index(values.argmax(), values.shape)
    fixed = uncertainty(0.0)
    assert_allclose([values[i, j], fixed.max()], [1.227, 2.278], atol=0.0005, rtol=0)
    assert_allclose(
        [heights[i], heights[j], heights[fixed.argmax()]],
        [0.646, 1.293, 0.828],
        atol=0.001035,
        rtol=0,
    )


def test_mean_and_range(quadratic):
    from thegeodesy.metrology import Quantity

    from gmeterpy.models import VerticalGravityProfile

    origin = Quantity(0.0 * u.mm, uncertainty=1)
    result = quadratic.mean_gradient(75 * u.cm + origin, 25 * u.cm + origin)
    assert_allclose(result.nominal.m_as(u.uGal / u.m), -288, atol=1e-10, rtol=0)
    # Common 1 mm shift multiplies the curvature (24 µGal/m²).
    assert_allclose(
        result.uncertainty.std.magnitude, np.sqrt(2 + 0.024**2), atol=1e-10, rtol=0
    )
    assert_allclose(
        [g.nominal.magnitude for g in quadratic.gradient_range()],
        [-300, -276],
        atol=1e-10,
        rtol=0,
    )
    profile = VerticalGravityProfile((0, 0, -3, 1), station="A", height_datum="mark")
    assert profile.gradient_range(0, 2) == (-3, 0)
    assert_allclose(profile.mean_gradient(0, [1, 2]), [-2, -2])
    with pytest.raises(ValueError, match="increasing"):
        quadratic.mean_gradient(1 * u.m, 100 * u.cm)
    with pytest.raises(ValueError, match="range"):
        quadratic.mean_gradient(-1 * u.m, 1 * u.m)


def test_secant_signed_uncertainty(quadratic, sochi_fit):
    from thegeodesy.metrology import Quantity

    from gmeterpy.models import VerticalGravityProfile

    offset = Quantity(0.0 * u.mm, uncertainty=2)
    departure, mid = quadratic.max_secant_departure(offset, offset + 1 * u.m)
    assert_allclose(
        [departure.nominal.m_as(u.uGal), departure.uncertainty.std.magnitude],
        [-3, np.sqrt(0.5)],
        rtol=0,
        atol=1e-10,
    )
    assert mid.uncertainty.std.m_as(u.mm) == pytest.approx(2)
    assert_allclose(
        sochi_fit.profile.max_secant_departure(0.258, 1.293),
        [-3.0124395466, 0.7755],
        rtol=0,
        atol=1e-10,
    )
    # For h³ on [0,1] the chord is h and the stationary point is 1/sqrt(3).
    profile = VerticalGravityProfile(
        (981000000, -300, 0, 1), station="A", height_datum="mark"
    )
    assert_allclose(
        profile.max_secant_departure(0, 1),
        [-2 / (3 * np.sqrt(3)), 1 / np.sqrt(3)],
        rtol=0,
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="increasing"):
        quadratic.max_secant_departure(1 * u.m, 0 * u.m)
