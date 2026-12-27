"""
Test atmospheric pressure correction.

"""

import os

import numpy as np
from thegeodesy import u

from gmeterpy.models.atmosphere import (
    atmospheric_pressure_correction,
    normal_pressure,
)

# load test data
path = os.path.dirname(os.path.abspath(__file__))
fname = os.path.join(path, "data/atmospheric_pressure_correction.txt")
height, t_pressure, t_atm_corr = np.loadtxt(
    fname, usecols=(0, 1, 2), unpack=True, dtype=np.float32
)

height = height * u.m
t_pressure = t_pressure * u.Pa
t_atm_corr = t_atm_corr * u.uGal


def test_normal_pressure():
    """Test normal pressure calculation."""
    pressure = normal_pressure(height)

    assert isinstance(pressure, u.Quantity)

    np.testing.assert_array_almost_equal(
        pressure.magnitude, t_pressure.magnitude, decimal=1
    )

    # Numerical formula from IAGBN
    t_pn_num = 101325 * (1 - 0.0065 * height.magnitude / 288.15) ** 5.2559

    np.testing.assert_array_almost_equal(pressure.magnitude, t_pn_num, decimal=1)


def test_atmospheric_pressure_corrections():
    """Test atmospheric pressure correction."""
    # "measured" pressure, in Pa
    measured_pressure = 99536 * u.Pa

    atm_corr = atmospheric_pressure_correction(height, measured_pressure)

    assert isinstance(atm_corr, u.Quantity)

    np.testing.assert_array_almost_equal(
        atm_corr.magnitude, t_atm_corr.magnitude, decimal=1
    )


def test_barometer_scale_and_pressure_units():
    """At sea level an excess of 100 Pa gives +0.3 µGal at the default scale."""
    observed = np.array([101225, 101325, 101425]) * u.Pa
    station = 0 * u.km
    mercury = u.mmHg
    factor = 0.3 * u.uGal / u.mbar

    standard = atmospheric_pressure_correction(station, observed)
    converted = atmospheric_pressure_correction(
        station, observed.to(mercury), factor.to(u.uGal / mercury)
    )

    # Conversion roundoff at 10^5 Pa before subtracting the reference.
    for correction in (standard, converted):
        np.testing.assert_allclose(
            correction.m_as(u.uGal), [-0.3, 0, 0.3], atol=1e-12, rtol=0
        )
