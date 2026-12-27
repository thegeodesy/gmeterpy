"""Atmospheric pressure correction.

This module contains the atmospheric correction to the gravity observations.

"""

from thegeodesy import u
from thegeodesy.conventions.constants import g0
from thegeodesy.metrology import magnitude_in


def normal_pressure(height: u.Quantity) -> u.Quantity:
    r"""Normal atmospheric pressure.

    Parameters
    ----------
    height : pint.Quantity
        Height above sea level.

    Returns
    -------
    pn : pint.Quantity
        Normal pressure.

    Notes
    -----
    The normal pressure is referred to the DIN5450 (ISO 2533:1975)
    Standard Atmosphere [1]_:

    .. math::

       p_n = 101325 \left(1 -
       0.0065 \dfrac{H}{288.15}\right)^{5.2559}\quad [\textrm{Pa}]

    where :math:`H` -- physical height of the station in metres.

    Reference
    ---------
    .. [1] International Organization for Standardization
       1975 Standard Atmosphere ISO 2533 1975

    """
    return _pressure_pa(magnitude_in(height, u.m)) * u.Pa


# ISO 2533:1975. Retain the four-decimal exponent used by the reduction.
_SEA_LEVEL_PA = 101325.0
_LAPSE_K_M = 0.0065
_TEMPERATURE_K = 288.15
_MOLAR_MASS_KG_MOL = 0.028964420
_GAS_CONSTANT_J_MOL_K = 8.31432
_EXPONENT = round(
    float(g0.m_as(u.m / u.s**2))
    * _MOLAR_MASS_KG_MOL
    / (_GAS_CONSTANT_J_MOL_K * _LAPSE_K_M),
    4,
)


def _pressure_pa(height_m):
    """Standard pressure in Pa at physical height in metres."""
    return _SEA_LEVEL_PA * (1 - _LAPSE_K_M * height_m / _TEMPERATURE_K) ** _EXPONENT


def atmospheric_pressure_correction(
    height: u.Quantity,
    pressure: u.Quantity,
    barometric_factor: u.Quantity = 0.3 * u.uGal / u.mbar,
) -> u.Quantity:
    r"""Atmospheric pressure correction.

    Parameters
    ----------
    height : pint.Quantity
        Height above sea level.
    pressure : pint.Quantity
        Observed atmospheric pressure.
    barometric_factor : pint.Quantity
        Barometric factor.
        Default is 0.3 uGal / mBar as recommended by IAG.

    Returns
    -------
    delta_g_atm : pint.Quantity
        Atmospheric pressure correction.

    Notes
    -----
    The lumped effects of direct gravitation of air mass changes and indirect
    effect via deformation of the solid earth have been determined
    empirically from air pressure variations. It is recommended to
    reduce these effects through (IAG 1983 resolution no. 9)

    .. math::

       \Delta g = 0.30\times 10^{-10} (p_a - p_n)\quad [\textrm{ms}^{-2}]

    where :math:`p_a` -- actual observed air pressure,
    :math:`p_n` -- normal pressure calculated by
    `gmeterpy.models.atmosphere.normal_pressure` function,
    0.3 uGal / mBar -- default barometric factor.

    The actual value of :math:`p_n` needs to be documented.

    """
    observed_pa = magnitude_in(pressure, u.Pa)
    reference_pa = _pressure_pa(magnitude_in(height, u.m))
    factor = magnitude_in(barometric_factor, u.uGal / u.Pa)

    return (factor * (observed_pa - reference_pa)) * u.uGal
