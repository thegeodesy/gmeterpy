"""Atmospheric pressure correction.

This module contains the atmospheric correction to the gravity observations.

"""

import gmeterpy.constants as c
import gmeterpy.units as u


@u.quantity_input
def normal_pressure(height: u.m) -> u.Pa:
    r"""Normal atmospheric pressure.

    Parameters
    ----------
    height : ~astropy.units.Quantity
        Height above sea level.

    Returns
    -------
    pn : ~astropy.units.Quantity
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
    return _pressure_pa(height.to_value(u.m)) * u.Pa


# ISO 2533:1975. Retain the four-decimal exponent used by the reduction.
_SEA_LEVEL_PA = c.p0.to_value(u.Pa)
_LAPSE_K_M = c.L.to_value(u.K / u.m)
_TEMPERATURE_K = c.Tn.to_value(u.K)
_EXPONENT = (c.gn * c.M / c.R / c.L).to_value(u.one).round(4)


def _pressure_pa(height_m):
    """Standard pressure in Pa at physical height in metres."""
    return _SEA_LEVEL_PA * (1 - _LAPSE_K_M * height_m / _TEMPERATURE_K) ** _EXPONENT


@u.quantity_input
def atmospheric_pressure_correction(
    height: u.m, pressure: u.Pa, barometric_factor: u.uGal / u.mbar = c.atm_sens
) -> u.uGal:
    r"""Atmospheric pressure correction.

    Parameters
    ----------
    height : ~astropy.units.Quantity
        Height above sea level.
    pressure : ~astropy.units.Quantity
        Observed atmospheric pressure.
    barometric_factor : ~astropy.units.Quantity
        Barometric factor.
        Default is 0.3 uGal / mBar as recommended by IAG.

    Returns
    -------
    delta_g_atm : ~astropy.units.Quantity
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
    observed_pa = pressure.to_value(u.Pa)
    reference_pa = _pressure_pa(height.to_value(u.m))
    factor = barometric_factor.to_value(u.uGal / u.Pa)

    return (factor * (observed_pa - reference_pa)) * u.uGal
