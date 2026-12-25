"""Independent checks on the solid Earth response."""

import numpy as np
import pytest
from astropy.time import Time
from scipy.special import lpmv

from gmeterpy.models.tides._response import gravimetric_factor, station_response


@pytest.mark.parametrize(
    "frequency, base, upper",
    [
        (0.893244059, 1.15425, 0.00009),  # Q1
        (0.929535707, 1.15424, 0.00008),  # O1
        (0.997262091, 1.14915, -0.00010),  # P1
        (1.002737909, 1.13489, -0.00057),  # K1
        (1.005475818, 1.26977, 0.00388),  # psi1
        (1.008213730, 1.17029, 0.00060),  # phi1
        (1.075940112, 1.15627, 0.00013),  # OO1
    ],
)
def test_diurnal_resonances(frequency, base, upper):
    # Compare Eq. 23 with the independently rounded DDW99 Table 9.
    latitude = np.deg2rad(50)
    expected = base + upper * np.sqrt(3 / 8) * (7 * np.sin(latitude) ** 2 - 3)

    assert gravimetric_factor(2, 1, frequency, latitude) == pytest.approx(
        expected, abs=6e-5
    )


def test_long_period_interpolation():
    # At a pole the unnormalized zonal harmonics are all unity.
    def factor(frequency):
        return gravimetric_factor(2, 0, frequency, np.pi / 2)

    first = 1.16144 + (0.00013 * 3 - 0.00121) / np.sqrt(5)
    second = 1.15924 + (0.00013 * 3 - 0.00119) / np.sqrt(5)
    last = 1.15743 + (0.00013 * 3 - 0.00118) / np.sqrt(5)

    assert factor(1e-6) == pytest.approx(first, abs=1e-12)
    assert factor(np.sqrt(0.000147094 * 0.002737909)) == pytest.approx(
        (first + second) / 2, abs=1e-12
    )
    assert factor(0.3) == pytest.approx(last, abs=1e-12)


def test_degree_three_mixing():
    latitude = np.deg2rad(-37)
    x = np.sin(latitude)

    expected = 1.07079 + (
        0.00008 * np.sqrt(11 / 30) * lpmv(1, 5, x)
        - 0.00306 * np.sqrt(3 / 2) * lpmv(1, 1, x)
    ) / (np.sqrt(7 / 12) * lpmv(1, 3, x))

    assert gravimetric_factor(3, 1, 1, latitude) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("latitude", [0, -np.pi / 2, np.pi / 2])
def test_removable_zeros(latitude):
    for order in range(4):
        value = gravimetric_factor(3, order, 1, latitude)
        nearby = gravimetric_factor(3, order, 1, latitude * (1 - 1e-6) + 1e-7)

        assert value == pytest.approx(nearby, abs=1e-12)


def test_interior_node():
    with pytest.raises(ValueError, match="harmonic node"):
        gravimetric_factor(2, 0, 0.03, np.arcsin(np.sqrt(1 / 3)))


def test_permanent_attraction():
    tt = Time([2451545, 2451545 + 36525], format="jd", scale="tt")

    # Wziontek et al. (2021), Eqs. 2-3 at the WGS84 semi-axes.
    _, equator = station_response(0, 0, tt)
    _, pole = station_response(-90, 0, tt)

    np.testing.assert_allclose(equator, [30.48539765, 30.49480478], rtol=0, atol=1e-8)
    np.testing.assert_allclose(pole, [-60.76637176, -60.78512295], rtol=0, atol=1e-8)

    latitude, correction = station_response(45, 0, tt)

    assert np.rad2deg(latitude) == pytest.approx(44.80757678, abs=1e-8)
    assert correction[0] == pytest.approx(-15.06384990, abs=1e-8)
