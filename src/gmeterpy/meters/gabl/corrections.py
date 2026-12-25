"""Model inputs and signed corrections for GABL occupations.

Fit the drops first. The two providers can replace their corresponding
terms independently in the existing correction registry. Ocean loading
remains a separate, explicitly supplied correction.

Examples
--------
Use the drop index and coordinate columns of a fitted project. Here a
short table stands in for the result of ``project.proc_drops()``.

>>> import pandas as pd
>>> from astropy import units as u
>>> from gmeterpy.meters.gabl.core import GABLProject
>>> from gmeterpy.meters.gabl import corrections
>>> epochs = pd.date_range("2020-06-01", periods=2, freq="30s")
>>> rows = pd.DataFrame({"g": [981000003., 981000000.], "lat": 48., "lon": 15.},
...                     index=epochs)
>>> project = GABLProject(data=rows)
>>> station = dict(time="time", latitude="lat", longitude="lon",
...                ellipsoidal_height=280 * u.m)
>>> project.set_correction("c_tide", corrections.solid_earth_tide, **station)
>>> project.set_correction("c_polar", corrections.polar_motion, **station)
>>> project.quantity("c_tide").info.meta["earth_orientation"]["status"]
'final'
>>> project.quantity("xp").unit == u.arcsec
True
>>> project.refresh_corrections("c_polar")
>>> sorted(project.corrections)
['c_polar', 'c_tide']
"""

from typing import NamedTuple

import erfa
import numpy as np
from astropy import units as u
from astropy.time import Time

from gmeterpy.models.polar_motion import get_polar_motion, polar_motion_correction

__all__ = ["PolarMotion", "polar_motion", "solid_earth_tide"]


class PolarMotion(NamedTuple):
    """Signed gravity correction in µGal and its IERS pole coordinates in arcseconds."""

    correction: u.Quantity
    xp: u.Quantity
    yp: u.Quantity


def _angle(name, angle, shape, limit):
    if not angle.isscalar and angle.shape != shape:
        raise ValueError(f"Expected one {name} per drop or a scalar")

    values = angle.to_value(u.deg)
    if not np.isrealobj(values) or np.any(getattr(angle, "mask", False)):
        raise ValueError(f"Expected real, unmasked {name}")

    value = float(np.ravel(values)[0])
    if not -limit <= value <= limit or not np.all(values == value):
        raise ValueError(f"Expected one station {name} within ±{limit} degrees")
    return value * u.deg


@u.quantity_input(latitude=u.deg, longitude=u.deg, ellipsoidal_height=u.m)
def _station(time, latitude, longitude, ellipsoidal_height):
    if (
        not isinstance(time, Time)
        or time.scale != "utc"
        or time.ndim != 1
        or not time.size
    ):
        raise ValueError("Expected a nonempty vector of UTC drop times")

    lat = _angle("latitude", latitude, time.shape, 90)
    lon = _angle("longitude", longitude, time.shape, 180)

    height = ellipsoidal_height.to(u.m)
    if (
        not height.isscalar
        or not np.isrealobj(height)
        or getattr(height, "mask", False)
        or not np.isfinite(height.value)
    ):
        raise ValueError("Expected one finite ellipsoidal height for the station")

    return lat, lon, height


def solid_earth_tide(
    time, latitude, longitude, ellipsoidal_height, *, earth_orientation="final"
):
    """Predict the signed solid Earth tide correction at GABL drop epochs.

    Register this provider as ``c_tide`` with `GABLProject.set_correction`.
    The PyGTide prediction uses the KSM03 catalogue and the station response
    described in `gmeterpy.models.tides.solid_earth_tide`. Adding it to
    downward-positive gravity yields zero-tide gravity. It excludes both
    ocean loading and polar motion.

    Parameters
    ----------
    time : astropy.time.Time
        Nonempty vector of UTC drop times. Repeated and unsorted times
        are allowed. Bind the observation index with ``time="time"``.
    latitude, longitude : astropy.units.Quantity
        WGS84 geodetic angles, positive north (±90°) and east (±180°).
        Supply scalars or the constant drop columns ``lat`` and ``lon``.
    ellipsoidal_height : astropy.units.Quantity
        Scalar WGS84 height of the observation point, from -500 to 5000 m.
        Supply it explicitly. The station elevation in ``height`` is used
        for air pressure and need not be an ellipsoidal height.
    earth_orientation : {'final', 'rapid', 'predicted'}, optional
        Use final IERS B UT1 by default. Permit observed IERS A values
        with ``'rapid'`` and additionally forecasts with ``'predicted'``.

    Returns
    -------
    astropy.units.Quantity
        One signed correction in µGal per drop in input order. Model and
        Earth orientation provenance are available in ``info.meta``.

    Raises
    ------
    TypeError
        If a station coordinate is supplied without a unit.
    ValueError
        For invalid or mixed coordinates, unsupported UTC epochs or
        unavailable Earth orientation data under the selected policy.
    astropy.units.UnitsError
        If an angle or height has incompatible units.
    RuntimeError
        If the prediction fails or the input files change during use.

    Examples
    --------
    >>> from astropy import units as u
    >>> from astropy.time import Time
    >>> epochs = Time(["2020-06-01T12:00:00"], scale="utc")
    >>> tide = solid_earth_tide(epochs, 48 * u.deg, 15 * u.deg, 280 * u.m)
    >>> tide.shape, tide.unit == u.uGal
    ((1,), True)
    """
    from gmeterpy.models import tides

    lat, lon, height = _station(time, latitude, longitude, ellipsoidal_height)
    return tides.solid_earth_tide(
        time, lat, lon, height, earth_orientation=earth_orientation
    )


def polar_motion(
    time, latitude, longitude, ellipsoidal_height, *, earth_orientation="final"
):
    """Predict the signed polar motion correction and the poles used for it.

    Register this provider as ``c_polar`` with `GABLProject.set_correction`.
    It replaces the instrument term and supplies ``xp`` and ``yp`` to the
    drop and occupation reports. Each refresh interpolates both coordinates
    again at the current epochs. Removing this provider or switching back
    to an instrument correction restores the original pole inputs and
    allows direct edits to them again.

    Parameters
    ----------
    time : astropy.time.Time
        Nonempty UTC vector in drop order, including repeated epochs.
    latitude, longitude : astropy.units.Quantity
        WGS84 geodetic angles, positive north (±90°) and east (±180°).
        Supply scalars or the constant drop columns ``lat`` and ``lon``.
    ellipsoidal_height : astropy.units.Quantity
        Scalar height of the observation point above the WGS84 ellipsoid.
        Supply it separately from the elevation used for pressure.
    earth_orientation : {'final', 'rapid', 'predicted'}, optional
        Use final IERS B pole coordinates by default. Permit observed
        IERS A values with ``'rapid'`` and forecasts with ``'predicted'``.
        The tide model has its own choice of UT1 data.

    Returns
    -------
    PolarMotion
        One additive correction in µGal and two pole coordinates in arcseconds
        per drop. The correction metadata records the station geometry and
        IERS data used. Positive corrections increase downward gravity.

    Raises
    ------
    TypeError
        If a station coordinate is supplied without a unit.
    ValueError
        For invalid or mixed coordinates, unsupported UTC epochs or
        unavailable pole data under the selected policy.
    astropy.units.UnitsError
        If an angle or height has incompatible units.
    RuntimeError
        If an input file changes during use.

    Notes
    -----
    ERFA converts WGS84 coordinates to geocentric latitude and radius.
    `gmeterpy.models.polar_motion.polar_motion_correction` implements the
    Wahr (1985) correction with gravimetric factor 1.164, without subtracting
    a mean pole or including ocean loading.

    Examples
    --------
    >>> from astropy import units as u
    >>> from astropy.time import Time
    >>> epochs = Time(["2020-06-01T12:00:00"], scale="utc")
    >>> pole = polar_motion(epochs, 48 * u.deg, 15 * u.deg, 280 * u.m)
    >>> pole.correction.shape, pole.xp.unit == u.arcsec
    ((1,), True)
    """
    lat, lon, height = _station(time, latitude, longitude, ellipsoidal_height)
    x, y, z = erfa.gd2gc(
        erfa.WGS84, lon.to_value(u.rad), lat.to_value(u.rad), height.value
    )
    geocentric_lat = np.arctan2(z, np.hypot(x, y)) * u.rad
    radius = np.linalg.norm([x, y, z]) * u.m

    xp, yp = get_polar_motion(time, earth_orientation=earth_orientation)
    correction = polar_motion_correction(xp, yp, geocentric_lat, lon, radius=radius)
    correction.info.meta = {
        **xp.info.meta,
        "latitude_deg": lat.value,
        "longitude_deg": lon.value,
        "ellipsoidal_height_m": height.value,
        "geocentric_latitude_deg": geocentric_lat.to_value(u.deg),
        "radius_m": radius.value,
    }
    return PolarMotion(correction, xp, yp)
