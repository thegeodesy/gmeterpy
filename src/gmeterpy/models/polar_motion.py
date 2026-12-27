"""Terrestrial pole coordinates and their separate gravity correction."""

import warnings

import numpy as np
from astropy.time import Time
from astropy.utils import iers
from thegeodesy import u
from thegeodesy.conventions.constants import omega
from thegeodesy.metrology import magnitude_in

from gmeterpy.models.measurement import Measurement

from ._earth_orientation import select_earth_orientation

__all__ = ["get_polar_motion", "get_polar_motion_auto", "polar_motion_correction"]


_AUTO_STATUS = {
    iers.FROM_IERS_B: "IERS_B",
    iers.FROM_IERS_A: "IERS_A",
    iers.FROM_IERS_A_PREDICTION: "IERS_A",
    iers.TIME_BEFORE_IERS_RANGE: "OUT_OF_RANGE",
    iers.TIME_BEYOND_IERS_RANGE: "OUT_OF_RANGE",
}


_NOT_FROM_IERS_B = """\
Some pole coordinates are not from IERS Bulletin B and are not final.
They will change in the future. This may affect precision depending on the time
elapsed since the latest release of the IERS Bulletin B.

Please check your dates, update IERS tables or redo calculations
when the Bulletin B will be released on your dates.
"""


def get_polar_motion_auto(time, return_status=False):
    """Look up pole coordinates using Astropy's automatic IERS table.

    This preserves the lookup used by existing GABL reductions. For an
    offline calculation restricted to final coordinates, use
    `gmeterpy.models.polar_motion.get_polar_motion`.

    Parameters
    ----------
    time : astropy.time.Time or array_like
        Observation epochs. Numeric inputs are Julian dates in UTC.
    return_status : bool, optional
        Include the source of each coordinate pair. Default is False.

    Returns
    -------
    xp, yp : pint.Quantity
        Terrestrial pole coordinates in arcseconds, shaped like the input.
    status : list of str, optional
        Flat list in observation order when requested. The legacy labels
        are `"IERS_B"` for final values, `"IERS_A"` for rapid or predicted
        values and `"OUT_OF_RANGE"` for the nearest endpoint outside coverage.

    Warns
    -----
    UserWarning
        If any coordinate pair lacks final IERS B status. Astropy may
        download updated tables when its automatic downloads are enabled.

    Examples
    --------
    >>> from astropy.time import Time
    >>> from thegeodesy import u
    >>> from astropy.utils import iers
    >>> from gmeterpy.models import get_polar_motion_auto
    >>> epoch = Time("2020-06-01", scale="utc")
    >>> with iers.conf.set_temp("auto_download", False):
    ...     xp, yp, status = get_polar_motion_auto(epoch, return_status=True)
    >>> xp.units == yp.units == u.arcsec, status
    (True, ['IERS_B'])
    """
    xp, yp, status = iers.IERS_Auto.open().pm_xy(time, return_status=True)
    xp = u.Quantity(xp.to_value("arcsec"), u.arcsec)
    yp = u.Quantity(yp.to_value("arcsec"), u.arcsec)

    if np.any(status != iers.FROM_IERS_B):
        warnings.warn(_NOT_FROM_IERS_B, stacklevel=2)

    if return_status:
        return xp, yp, [_AUTO_STATUS.get(code, code) for code in status.ravel()]

    return xp, yp


def get_polar_motion(time, return_status=False, *, earth_orientation="final"):
    """Interpolate IERS pole coordinates at UTC observation epochs.

    Pass ``xp.quantity`` and ``yp.quantity`` to `polar_motion_correction`.
    Both coordinates use final IERS B values
    wherever available. For recent observations, choose whether to allow
    rapid estimates or predictions from the installed IERS A file.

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
    earth_orientation : {'final', 'rapid', 'predicted'}, optional
        The default, ``'final'``, requires final IERS B coordinates.
        ``'rapid'`` also permits observed IERS A estimates after the last
        final row. ``'predicted'`` additionally permits IERS A forecasts.
        Later releases can revise rapid estimates and forecasts.

    Returns
    -------
    xp, yp : gmeterpy.models.Measurement
        Pole coordinates in arcseconds with the shape of `time`. Positive x
        points towards the Greenwich meridian and positive y towards 90°
        west. Each measurement records the data release, coverage, input
        checksums and least certain source used in `metadata`.
    status : list of str, optional
        Only returned when `return_status` is True. Each entry is
        ``'IERS_B'`` (final), ``'IERS_A'`` (rapid) or ``'IERS_A_PREDICTION'``
        (predicted). A scalar time gives a one-element list.

    Raises
    ------
    ValueError
        If a time is missing, nonfinite, outside the selected coverage or
        supplied in a time scale other than UTC, the policy is unknown,
        or the data contain a gap or invalid quality flag.
    RuntimeError
        If an input file changes while being read.

    Notes
    -----
    The method interpolates linearly between consecutive UTC midnights in
    the installed ``astropy-iers-data`` package. The less certain endpoint
    determines the status of the whole UTC day, including its opening
    midnight. The last available midnight is an upper endpoint only.
    Bulletin A flags for polar motion can differ from those for UT1.
    No downloads, extrapolation or mean pole subtraction are performed.

    Examples
    --------
    >>> from astropy.time import Time
    >>> from thegeodesy import u
    >>> from gmeterpy.models.polar_motion import get_polar_motion
    >>> epochs = Time(["2020-06-01T12:00:00", "2020-06-02T00:00:00"], scale="utc")
    >>> xp, yp, status = get_polar_motion(epochs, return_status=True)
    >>> xp.quantity.shape, yp.quantity.units == u.arcsec, status
    ((2,), True, ['IERS_B', 'IERS_B'])
    >>> xp, yp = get_polar_motion(epochs, earth_orientation="predicted")
    >>> xp.metadata["earth_orientation"]["status"]
    'final'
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

    table = select_earth_orientation(time, earth_orientation, component="pole")

    xp = np.interp(time.mjd, table.mjd, table.x) * u.arcsec
    yp = np.interp(time.mjd, table.mjd, table.y) * u.arcsec
    metadata = {
        "earth_orientation": table.metadata,
        "inputs_sha256": table.inputs_sha256,
    }
    xp, yp = Measurement(xp, metadata), Measurement(yp, metadata)

    if return_status:
        labels = {
            "final": "IERS_B",
            "rapid": "IERS_A",
            "predicted": "IERS_A_PREDICTION",
        }
        return xp, yp, [labels[status] for status in table.status(time).flat]

    return xp, yp


def polar_motion_correction(xp, yp, lat, lon, radius=6378136 * u.m, delta=1.164):
    r"""Calculate the additive gravity correction for polar motion.

    Add this value once to downward-positive gravity observations that
    still include the effect of polar motion. The solid Earth tide returned
    by `gmeterpy.models.tides.solid_earth_tide` excludes this term.

    Parameters
    ----------
    xp, yp : pint.Quantity
        Terrestrial pole coordinates as angles in the IERS convention.
        Pass the ``quantity`` fields of the measurements from
        `get_polar_motion` or independently determined coordinates.
    lat : pint.Quantity
        Geocentric station latitude, positive north, from -90 to 90 degrees.
        Convert geodetic latitude to geocentric latitude before calling.
    lon : pint.Quantity
        Station longitude, positive east of Greenwich.
    radius : pint.Quantity, optional
        Geocentric distance of the observation point. The default is the
        conventional equatorial radius of 6 378 136 m used by gMeterPy.
    delta : float, optional
        Dimensionless gravimetric amplitude factor for the elastic response
        of the Earth. The default is 1.164.

    Returns
    -------
    correction : pint.Quantity
        Additive correction in microgals (µGal). Scalar inputs give a scalar.
        Array inputs follow NumPy broadcasting rules.

    Raises
    ------
    TypeError
        If an angle or the radius is supplied without a unit.
    ValueError
        If the units are incompatible with an angle or a length, or the
        input shapes cannot be broadcast together.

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
    >>> from thegeodesy import u
    >>> from gmeterpy.models.polar_motion import polar_motion_correction
    >>> correction = polar_motion_correction(
    ...     0.1375 * u.arcsec, 0.3944 * u.arcsec, 55.855 * u.deg, 37.516 * u.deg
    ... )
    >>> round(float(correction.m_as(u.uGal)), 2)
    2.33
    """
    correction = _polar_acceleration(
        magnitude_in(xp, u.rad),
        magnitude_in(yp, u.rad),
        magnitude_in(lat, u.rad),
        magnitude_in(lon, u.rad),
        magnitude_in(radius, u.m),
        omega.m_as(u.rad / u.s),
        delta,
    )
    return (correction * u.m / u.s**2).to(u.uGal)


def _polar_acceleration(xp, yp, lat, lon, radius, rotation, delta):
    """Acceleration in m/s² for angles in radians, radius in m and rate in rad/s."""
    delta_lat = xp * np.cos(lon) - yp * np.sin(lon)
    return -delta * rotation**2 * radius * np.sin(2 * lat) * delta_lat
