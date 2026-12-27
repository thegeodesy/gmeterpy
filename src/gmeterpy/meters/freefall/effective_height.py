"""Effective measurement position along a downward free-fall trajectory."""

import gmeterpy.units as u


@u.quantity_input(initial_velocity=u.m / u.s, drop_duration=u.s)
def free_fall_effective_measurement_height(initial_velocity, drop_duration):
    """Find the effective measurement position below the first crossing.

    Parameters
    ----------
    initial_velocity : astropy.units.Quantity
        Downward speed at the first crossing, convertible to m/s.
    drop_duration : astropy.units.Quantity
        Positive time between the first and last crossings.

    Returns
    -------
    astropy.units.Quantity
        Downward distance in the product of the supplied speed and time
        units, with the broadcast shape of the inputs.
        Subtract this distance from the starting height for an upward datum.

    Notes
    -----
    This analytical approximation uses a fixed acceleration of 9.81 m/s².
    The effective height is the position where the fitted gravity is
    insensitive to the assumed vertical gradient [1]_.

    References
    ----------
    .. [1] Timmen, L. (2003). Precise definition of the effective measurement
       height of free-fall absolute gravimeters. Metrologia, 40(2), 62.

    Examples
    --------
    >>> from gmeterpy import units as u
    >>> height = free_fall_effective_measurement_height(0.4412051*u.m/u.s,
    ...                                                 236.6589*u.ms)
    >>> round(float(height.to_value(u.m)), 6)
    0.144878
    """
    velocity = initial_velocity.to_value(u.m / u.s)
    duration = drop_duration.to_value(u.s)
    distance = _effective_distance(velocity, duration) * u.m
    return distance.to(initial_velocity.unit * drop_duration.unit)


def _effective_distance(v0, T):
    """Return the fall distance in metres for velocity in m/s and time in s."""
    g0 = 9.81
    v02 = v0**2
    v03 = v0**3
    g02 = g0**2
    g03 = g0**3
    T2 = T**2
    T3 = T**3

    h_eff_numerator = (
        56.0 * v0**4 * T
        + 102.4 * v03 * g0 * T2
        + 61.2 * v02 * g02 * T3
        + 14.0 * v0 * g03 * T**4
        + g0**4 * T**5
    )

    h_eff_denominator = (
        112.0 * v03 + 168.0 * v02 * g0 * T + 67.2 * v0 * g02 * T2 + 5.6 * g03 * T3
    )

    h_eff = h_eff_numerator / h_eff_denominator

    return h_eff


@u.quantity_input(initial_velocity=u.m / u.s, gravity=u.m / u.s**2)
def tod_to_t0_distance(initial_velocity, gravity):
    r"""Distance to the starting position of the drop (z=0) from t=0.

    The solution of the free-fall equation is determined at the
    starting point of data acquisition and not at the "top of the drop" (TOD).
    This function will return the distance between these two points.

    Parameters
    ----------
    initial_velocity : ~astropy.units.Quantity
        Initial velocity of the drop.
    gravity : ~astropy.units.Quantity
        Gravity from the solution of free fall equation.

    Returns
    -------
    distance: ~astropy.units.Quantity
        The distance to the starting position of the drop from the starting
        position of data acquisition.

    Notes
    -----
    The distance :math:`s` between two points in uniform acceleration is

    .. math::
        \Delta z = \dfrac{v_0^2}{2g},

    where :math:`v_0` is the initial velocity at :math:`t = 0`, :math:`g` is
    the gravity at :math:`t = 0`.

    """

    velocity = initial_velocity.to_value(u.m / u.s)
    acceleration = gravity.to_value(u.m / u.s**2)
    distance = (0.5 * velocity**2 / acceleration) * u.m
    return distance.to(initial_velocity.unit**2 / gravity.unit)
