"""Finite travel time of the optical signal in absolute gravimetry."""

from thegeodesy import u
from thegeodesy.conventions.constants import c
from thegeodesy.metrology import magnitude_in

from gmeterpy.models.measurement import Measurement

LIGHT_SAMPLING = ("esd", "est")


def finite_speed_of_light_correction(
    gravity, initial_velocity, drop_duration, beam_splitter_above=False, schema="est"
):
    r"""Calculate the additive light-time correction to fitted downward gravity.

    Apply this term once to gravity fitted using reception times. Omit it
    when crossing times have already been corrected for light travel.

    Parameters
    ----------
    gravity : pint.Quantity
        Fitted acceleration, positive downwards, convertible to m/s².
    initial_velocity : pint.Quantity
        Downward velocity at the first retained crossing, in speed units.
    drop_duration : pint.Quantity
        Positive elapsed time from the first to the last retained crossing.
    beam_splitter_above : bool, optional
        True for a splitter above the falling reflector. The default
        False places it below, giving a negative correction for a fall.
    schema : {"est", "esd"}, optional
        Sample levels equally spaced in time (EST, the generic default)
        or distance (ESD). Choose the spacing of the fitted observations.

    Returns
    -------
    gmeterpy.models.Measurement
        Signed acceleration to add to the fit, with the broadcast shape
        of the three physical inputs. Metadata records the sampling
        schema and optical geometry.

    Raises
    ------
    TypeError
        If a physical input is not a quantity from the shared registry.
    ValueError
        If the sampling schema is unknown or the physical units are incompatible.

    Notes
    -----
    For an unweighted quadratic trajectory fit, the first-order correction
    is :math:`\pm 3g(v_0 + g C_1)/c`, positive for a splitter above.
    EST uses :math:`C_1=T/2`. ESD uses the dense-level limit with the
    fitted initial velocity [1]_. The simplification :math:`4T/7` applies
    only at zero initial velocity. Sparse levels and robust weighting
    can require a correction at each crossing.

    References
    ----------
    .. [1] Nagornyi VD, Zanimonskiy YM, Zanimonskiy YY (2011) Correction due to
       the finite speed of light in absolute gravimeters. Metrologia 48:101–113,
       equations 39–41. doi: 10.1088/0026-1394/48/3/004

    Examples
    --------
    >>> from thegeodesy import u
    >>> from gmeterpy.meters.freefall import finite_speed_of_light_correction
    >>> correction = finite_speed_of_light_correction(
    ...     9.81 * u.m / u.s**2, 0.45 * u.m / u.s, 0.2359014785 * u.s, schema="esd"
    ... )
    >>> float(correction.quantity.m_as(u.uGal).round(3))
    -16.618
    """
    acceleration = u.m / u.s**2
    speed = u.m / u.s
    # Preserve complex inputs used to differentiate the trajectory model.
    correction = _light_acceleration(
        magnitude_in(gravity, acceleration),
        magnitude_in(initial_velocity, speed),
        magnitude_in(drop_duration, u.s),
        c.m_as(speed),
        1 if beam_splitter_above else -1,
        schema,
    )
    output_unit = gravity.units / c.units * initial_velocity.units
    fsol = (correction * acceleration).to(output_unit)

    metadata = {
        "effect": "finite_speed_of_light",
        "schema": schema,
        "beam_splitter_above": beam_splitter_above,
    }
    return Measurement(fsol, metadata)


def _light_acceleration(g0, v0, T, light_speed, sign, schema):
    """Signed correction in m/s² for SI accelerations, speeds and times."""
    if schema == "est":
        c1 = 0.5 * T
    elif schema == "esd":
        c1_u = T * (
            4 * g0**3 * T**3
            + 45 * g0**2 * T**2 * v0
            + 108 * g0 * T * v0**2
            + 70 * v0**3
        )
        c1_d = 7 * (
            g0**3 * T**3 + 12 * g0**2 * T**2 * v0 + 30 * g0 * T * v0**2 + 20 * v0**3
        )
        c1 = c1_u / c1_d
    else:
        raise ValueError(
            f"Unknown light sampling {schema!r}. Choose one of {LIGHT_SAMPLING}."
        )

    return sign * 3 * g0 / light_speed * (v0 + g0 * c1)
