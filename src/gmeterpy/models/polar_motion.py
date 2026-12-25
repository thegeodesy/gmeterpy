"""Terrestrial pole coordinates and their separate gravity correction."""

import numpy as np
from astropy import units as u
from astropy.time import Time

from gmeterpy.constants import omega

from ._earth_orientation import final_earth_orientation

__all__ = ["get_polar_motion", "polar_motion_correction"]


def get_polar_motion(time, return_status=False):
    """Interpolate final IERS pole coordinates at UTC observation epochs.

    Use the returned angles as the `xp` and `yp` arguments of
    `polar_motion_correction`. Both coordinates come from the same installed
    IERS B series as the UT1 values used for solid Earth tides.

    Parameters
    ----------
    time : astropy.time.Time or array_like
        UTC observation times. Numeric values are Julian dates in UTC,
        including the 2 400 000.5 day offset from modified Julian dates.
        Scalars and nonempty arrays are accepted. Times may repeat and
        need not be ordered.
    return_status : bool, optional
        If True, also return a flat list of source labels, one per epoch
        in row-major order. The default is False.

    Returns
    -------
    xp, yp : astropy.units.Quantity
        Pole coordinates in arcseconds with the shape of `time`. Positive x
        points towards the Greenwich meridian and positive y towards 90°
        west. Each quantity records the IERS B release, coverage and file
        checksum in `info.meta`.
    status : list of str, optional
        Only returned when `return_status` is True. Every label is
        `"IERS_B"`, including the single entry for a scalar time.

    Raises
    ------
    ValueError
        If a time is missing, nonfinite, outside final coverage or supplied
        in a time scale other than UTC, or the data contain a gap.

    Notes
    -----
    The method interpolates linearly between consecutive UTC midnights in
    Astropy's installed IERS C04 file. The last row supplies the upper
    endpoint of the final interval. No downloads, extrapolation or mean
    pole subtraction are performed.

    Examples
    --------
    >>> from astropy.time import Time
    >>> from gmeterpy.models.polar_motion import get_polar_motion
    >>> epochs = Time(["2020-06-01T12:00:00", "2020-06-02T00:00:00"], scale="utc")
    >>> xp, yp, status = get_polar_motion(epochs, return_status=True)
    >>> xp.shape, str(yp.unit), status
    ((2,), 'arcsec', ['IERS_B', 'IERS_B'])
    """
    if not isinstance(time, Time):
        time = Time(time, format="jd", scale="utc")

    if (
        time.scale != "utc"
        or not time.size
        or time.mask.any()
        or not np.isfinite(time.jd).all()
    ):
        raise ValueError("Expected nonempty, unmasked UTC epochs")

    table = final_earth_orientation()
    table.check_coverage(time)

    xp = np.interp(time.mjd, table.mjd, table.x) * u.arcsec
    yp = np.interp(time.mjd, table.mjd, table.y) * u.arcsec
    for angle in (xp, yp):
        angle.info.meta = {
            "earth_orientation": table.metadata,
            "inputs_sha256": {"iers_b": table.source_sha256},
        }

    if return_status:
        return xp, yp, ["IERS_B"] * time.size

    return xp, yp


@u.quantity_input(xp=u.rad, yp=u.rad, lat=u.deg, lon=u.deg, radius=u.m)
def polar_motion_correction(xp, yp, lat, lon, radius=6378136 * u.m, delta=1.164):
    r"""Calculate the additive gravity correction for polar motion.

    Add this value once to downward-positive gravity observations that
    still include the effect of polar motion. The solid Earth tide returned
    by `gmeterpy.models.tides.solid_earth_tide` excludes this term.

    Parameters
    ----------
    xp, yp : astropy.units.Quantity
        Terrestrial pole coordinates as angles in the IERS convention.
        Use the values from `get_polar_motion` for the observation epochs,
        or supply independently determined coordinates.
    lat : astropy.units.Quantity
        Geocentric station latitude, positive north, from -90 to 90 degrees.
        Convert geodetic latitude to geocentric latitude before calling.
    lon : astropy.units.Quantity
        Station longitude, positive east of Greenwich.
    radius : astropy.units.Quantity, optional
        Geocentric distance of the observation point. The default is the
        conventional equatorial radius of 6 378 136 m used by gMeterPy.
    delta : float, optional
        Dimensionless gravimetric amplitude factor for the elastic response
        of the Earth. The default is 1.164.

    Returns
    -------
    correction : astropy.units.Quantity
        Additive correction in microgals (µGal). Scalar inputs give a scalar.
        Array inputs follow NumPy broadcasting rules.

    Raises
    ------
    TypeError
        If an angle or the radius is supplied without a unit.
    astropy.units.UnitsError
        If the units are incompatible with an angle or a length.
    ValueError
        If the input shapes cannot be broadcast together.

    Notes
    -----
    Earth's rotation axis varies relative to the terrestrial frame, changing
    the centrifugal acceleration and deforming the Earth [1]_. With angles in
    radians, the correction in metres per second squared is

    .. math::

        \Delta g = -\delta\omega^2 r \sin(2\phi)
                    (x_p\cos\lambda - y_p\sin\lambda).

    Here :math:`\omega` is the mean angular velocity of the Earth,
    :math:`r` is the geocentric radius, and :math:`\phi,\lambda` are the
    station latitude and longitude. The formula uses the supplied pole
    coordinates directly. It applies no mean pole or ocean loading model.

    References
    ----------
    .. [1] Wahr, J. M. (1985), Deformation induced by polar motion,
       J. Geophys. Res., 90(B11), 9363–9368, https://doi.org/10.1029/JB090iB11p09363

    Examples
    --------
    >>> from astropy import units as u
    >>> from gmeterpy.models.polar_motion import polar_motion_correction
    >>> correction = polar_motion_correction(
    ...     0.1375 * u.arcsec, 0.3944 * u.arcsec, 55.855 * u.deg, 37.516 * u.deg
    ... )
    >>> round(float(correction.to_value(u.uGal)), 2)
    2.33
    """
    delta_lat = xp * np.cos(lon) - yp * np.sin(lon)
    delta_g_polar = -delta * omega**2 * radius * np.sin(2 * lat) * delta_lat

    return delta_g_polar.to(u.uGal, equivalencies=u.dimensionless_angles())
