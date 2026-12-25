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
    """Evaluate the degree-two diurnal response and its degree-four coupling."""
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

    The three degrees differ by two. Cancel the common ``cos(latitude)**order``
    and, for odd parity, ``sin(latitude)`` before evaluating at the poles or
    equator. The remaining polynomial is in ``sin(latitude)**2``.
    """
    derivative = Legendre.basis(degree).deriv(order).convert(kind=Polynomial)
    parity = (degree - order) % 2
    norm = sqrt(
        (2 * degree + 1) * factorial(degree - order) / factorial(degree + order)
    )

    return Polynomial(derivative.coef[parity::2] * norm)


def gravimetric_factor(degree, order, frequency, latitude):
    """Evaluate the in-phase gravity response of a periodic tidal wave.

    The factor scales the gravity effect that the same wave would produce
    on a rigid Earth. In the grouped prediction the strongest wave supplies
    the factor for its band. No station-specific amplitude or phase is fitted.

    Parameters
    ----------
    degree : int
        Spherical harmonic degree of the KSM03 constituent, from 2 to 6.
    order : int
        Spherical harmonic order, from zero to `degree` inclusive.
    frequency : float
        Positive frequency in cycles per mean solar day. The permanent
        component is evaluated separately by `station_response`.
    latitude : float
        Geocentric latitude in radians, positive north. Use the latitude
        of the observation point at its actual ellipsoidal height.

    Returns
    -------
    factor : float
        Dimensionless real gravimetric factor. A value of one corresponds
        to the rigid-Earth response.

    Raises
    ------
    ValueError
        If the contribution from neighbouring degrees is at least as large
        as the main harmonic in absolute value. Near such a node, scaling
        the whole band by a ratio of harmonics is ill-conditioned.

    Notes
    -----
    The inelastic, nonhydrostatic DDW99 model [1]_ couples harmonics of
    the same order whose degrees differ by two. For degree-two zonal waves,
    interpolate the tabulated coefficients linearly in log frequency and
    hold the endpoint values outside the tabulated range. The diurnal
    resonance formula uses signed cycles per sidereal day. The semidiurnal
    and degree-three factors depend on latitude and order.

    Use the constant factors 1.039 and 1.024 for degrees four and five.
    The grouped approximation leaves the small degree-six terms rigid.

    References
    ----------
    .. [1] Dehant, Defraigne & Wahr (1999), Tables 1, 9, 13 and 14 and
       Eq. 23, https://doi.org/10.1029/1998JB900051

    Examples
    --------
    Evaluate the K1 constituent at a geocentric latitude of 45 degrees.

    >>> import numpy as np
    >>> from gmeterpy.models.tides._response import gravimetric_factor
    >>> factor = gravimetric_factor(2, 1, 1.002737909, np.deg2rad(45))
    >>> round(float(factor), 6)
    1.134718
    """
    x = np.sin(latitude) ** 2

    if degree == 2 and order == 1:
        base, upper = _diurnal(frequency)
        return base + upper * sqrt(3 / 8) * (7 * x - 3)

    if degree == 2 and order == 2:
        return 1.16172 + 0.00010 * sqrt(0.75) * (7 * x - 1)

    if degree >= 4:
        return {4: 1.039, 5: 1.024, 6: 1.0}[degree]

    if degree == 2:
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

    if abs(mixing) >= abs(base * denominator):
        raise ValueError("Unstable gravimetric factor near a harmonic node")

    return base + mixing / denominator


def station_response(latitude_deg, height_m, tt):
    """Calculate geocentric latitude and the direct permanent tide correction.

    The periodic response depends on geocentric latitude. The permanent
    correction depends on the projection of the potential gradient along
    the ellipsoid normal, whose direction is given by geodetic latitude.

    Parameters
    ----------
    latitude_deg : float
        WGS84 geodetic latitude of the observation point in degrees,
        positive north.
    height_m : float
        WGS84 ellipsoidal height of the observation point in metres.
    tt : astropy.time.Time
        Scalar or array of observation epochs in Terrestrial Time (TT).
        The caller converts UTC to TT before evaluating the secular term.

    Returns
    -------
    latitude : float
        Geocentric latitude in radians for the periodic response.
    permanent : float or numpy.ndarray
        Additive correction in µGal with the same shape as `tt`. Apply it
        once alongside the periodic correction to obtain zero-tide gravity.

    Notes
    -----
    The direct degree-two potential is axially symmetric, so longitude
    drops out. Its coefficient is ``-2.9166 - 0.0009 * T`` in m²/s², where
    `T` is the number of Julian centuries of TT since J2000.0 [1]_. The
    potential uses the conventional reference radius 6 378 136.3 m.
    The station coordinates use the WGS84 ellipsoid.

    Projecting onto the outward normal gives the sign of the correction
    to add to downward-positive gravity. Unit response removes the direct
    attraction and leaves the permanent deformation in the observation.

    References
    ----------
    .. [1] Wziontek et al. (2021), Sect. 3.2, Eqs. 2-3,
       https://doi.org/10.1007/s00190-020-01438-9

    Examples
    --------
    Compare the two latitudes at a point on the ellipsoid at J2000.0.

    >>> import numpy as np
    >>> from astropy.time import Time
    >>> from gmeterpy.models.tides._response import station_response
    >>> latitude, permanent = station_response(45, 0, Time("J2000", scale="tt"))
    >>> round(float(np.rad2deg(latitude)), 6)
    44.807577
    >>> round(float(permanent), 3)
    -15.064
    """
    # Evaluate the station in the meridian at zero longitude.
    phi = np.deg2rad(latitude_deg)
    rho, _, z = erfa.gd2gc(erfa.WGS84, 0.0, phi, height_m)

    centuries = (tt.jd1 - 2451545.0 + tt.jd2) / 36525
    amplitude = -2.9166 - 0.0009 * centuries

    projection = 2 * z * np.sin(phi) - rho * np.cos(phi)
    permanent = 1e8 * 2 * amplitude * projection / (3 * 6378136.3**2)

    return np.arctan2(z, rho), permanent
