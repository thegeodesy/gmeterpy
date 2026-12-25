"""Real gravimetric factors and direct permanent attraction.

Dehant, Defraigne & Wahr (1999), https://doi.org/10.1029/1998JB900051
(DDW99), inelastic nonhydrostatic Earth. Frequencies are positive cycles
per mean solar day unless otherwise specified.
"""

from functools import cache
from math import factorial, sqrt

import erfa
import numpy as np
from numpy.polynomial import Legendre, Polynomial

# Adopted frequencies for the eleven long-period waves in DDW99 Table 9.
_ZONAL_FREQUENCIES = (
    0.000147094,
    0.002737909,
    0.005475819,
    0.03143472,
    0.036291647,
    0.067726384,
    0.073202203,
    0.10463692,
    0.10949385,
    0.14092856,
    0.14640441,
)
_ZONAL = (
    (
        1.16144,
        1.15924,
        1.15884,
        1.15800,
        1.15794,
        1.15770,
        1.15767,
        1.15754,
        1.15753,
        1.15744,
        1.15743,
    ),
    (0.00013,) * 11,
    (-0.00121,) + (-0.00119,) * 4 + (-0.00118,) * 6,
)
_DEGREE_THREE = (
    (1.07153, 0.00008, -0.00557),
    (1.07079, 0.00008, -0.00306),
    (1.07177, 0.00007, 0.0),
    (1.07338, 0.00006, 0.0),
)


def _diurnal(frequency):
    # DDW99 Eq. 23 and Tables 13-14 use signed cycles per sidereal day.
    omega = -frequency / 1.002737909
    modes = np.array([0.0024854, -1.0023182, -26.967196, 26.1731065])
    weights = (omega + 0.9269978) / (modes - omega)
    return (
        1.154244 + weights @ [-0.0030808, -0.00062654, 0.45152, 0.41516],
        0.000080986 + weights @ [-0.000025292, -0.000020658, 0.00021049, 0.00019719],
    )


@cache
def _harmonic(degree, order):
    """Normalized latitude polynomial for ratios in DDW99 Table 1.

    The three degrees differ by two. Cancel the common cos(latitude)**order
    and, for odd parity, sin(latitude) before evaluating at the poles or
    equator. The remaining polynomial is in sin(latitude)**2.
    """
    derivative = Legendre.basis(degree).deriv(order).convert(kind=Polynomial)
    parity = (degree - order) % 2
    norm = sqrt(
        (2 * degree + 1) * factorial(degree - order) / factorial(degree + order)
    )
    return Polynomial(derivative.coef[parity::2] * norm)


def gravimetric_factor(degree, order, frequency, latitude):
    """Return the real factor at a geocentric latitude in radians."""
    x = np.sin(latitude) ** 2
    if degree == 2 and order == 1:
        base, upper = _diurnal(frequency)
        return base + upper * sqrt(3 / 8) * (7 * x - 3)
    if degree == 2 and order == 2:
        return 1.16172 + 0.00010 * sqrt(0.75) * (7 * x - 1)
    if degree >= 4:
        # Hold the small degree-six constituents rigid.
        return {4: 1.039, 5: 1.024, 6: 1.0}[degree]
    if degree == 2:
        # Interpolate in log frequency and hold both endpoints.
        base, upper, lower = (
            np.interp(np.log(frequency), np.log(_ZONAL_FREQUENCIES), values)
            for values in _ZONAL
        )
    else:
        base, upper, lower = _DEGREE_THREE[order]
    denominator = _harmonic(degree, order)(x)
    mixing = upper * _harmonic(degree + 2, order)(x)
    if lower:
        mixing += lower * _harmonic(degree - 2, order)(x)
    # A scalar factor is ill-conditioned near a node. Do not scale the whole
    # band when the first-order mixing term dominates the main harmonic.
    if abs(mixing) >= abs(base * denominator):
        raise ValueError("Unstable gravimetric factor near a harmonic node")
    return base + mixing / denominator


def station_response(latitude_deg, height_m, tt):
    """Geocentric latitude and the direct permanent correction in microgal.

    Project the potential gradient onto the outward WGS84 ellipsoid normal.
    Use unit response to retain permanent deformation in zero-tide gravity.
    Wziontek et al. (2021), Eqs. 2-3, https://doi.org/10.1007/s00190-020-01438-9.
    """
    phi = np.deg2rad(latitude_deg)
    # This term is axially symmetric, so longitude can be set to zero.
    rho, _, z = erfa.gd2gc(erfa.WGS84, 0.0, phi, height_m)
    centuries = (tt.jd1 - 2451545.0 + tt.jd2) / 36525
    amplitude = -2.9166 - 0.0009 * centuries
    projection = 2 * z * np.sin(phi) - rho * np.cos(phi)
    permanent = 1e8 * 2 * amplitude * projection / (3 * 6378136.3**2)
    return np.arctan2(z, rho), permanent
