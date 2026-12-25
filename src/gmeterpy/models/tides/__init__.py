"""Tidal gravity predictions."""

import numpy as np
from astropy import units as u
from astropy.time import Time

from . import _pygtide

__all__ = ["solid_earth_tide"]


def _coordinate(name, value, unit, low, high):
    if not value.isscalar or not np.isrealobj(value) or getattr(value, "mask", False):
        raise ValueError(f"{name} must be a real, unmasked scalar")
    number = float(value.to_value(unit))
    if not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high} {unit}")
    return number


@u.quantity_input(latitude=u.deg, longitude=u.deg, height=u.m)
def solid_earth_tide(time, latitude, longitude, height, *, model="pygtide"):
    """Compute the solid Earth tide correction to add to observed gravity.

    Parameters
    ----------
    time : astropy.time.Time
        Scalar or nonempty vector of UTC epochs from 1972 within the installed
        IERS B and PyGTide UT1 tables. Leap-second instants are unsupported.
    latitude, longitude : astropy.units.Quantity
        Scalar WGS84 geodetic latitude and east longitude in angular units,
        within [-90, 90] and [-180, 180] degrees respectively.
    height : astropy.units.Quantity
        Scalar WGS84 ellipsoidal height between -500 and 5000 m.
    model : str, optional
        Prediction engine. Currently only "pygtide" is supported.

    Returns
    -------
    astropy.units.Quantity
        Additive zero-tide correction in microgal with the shape, order and
        repetitions of `time`. The result's `info.meta` records the station,
        model, input file digests and grids. Each block's wave groups contain
        the lower and upper frequencies in cycles per day, gravimetric factor
        and phase lead in degrees.

    Notes
    -----
    PyGTide uses ETERNA PREDICT and the KSM03 catalogue [1]_. For each
    interval we approximate the DDW99 response [2]_ by 26 frequency bands.
    Each band uses the real factor of its strongest wave and zero phase lead.
    We interpolate linearly between minute samples, using an hourly grid
    when every requested epoch in the interval falls on the hour. Gaps of a
    full day and the 366-day limit split intervals. Changing the interval
    can change the selected waves and the numerical result.

    The final IERS B table limits the accepted epochs. ETERNA uses PyGTide's
    own time files, which can include predicted UT1 values. Dates must precede
    the last UT1 record (2024-11-23 in the original 0.9.7 distribution).
    No data are downloaded. Near a harmonic node the grouped
    model raises ValueError if the degree-mixing term reaches or exceeds
    the main harmonic in absolute value.

    The correction removes direct permanent attraction once and retains
    permanent deformation [3]_. It excludes ocean loading, polar motion and
    length-of-day effects. No model uncertainty is estimated. Check which
    effects are already present before applying the correction.

    References
    ----------
    .. [1] Kudryavtsev (2004), https://doi.org/10.1007/s00190-003-0361-2
    .. [2] Dehant, Defraigne & Wahr (1999), https://doi.org/10.1029/1998JB900051
    .. [3] Wziontek et al. (2021), https://doi.org/10.1007/s00190-020-01438-9
    """
    if model != "pygtide":
        raise ValueError("The only supported solid Earth tide model is 'pygtide'")
    if not isinstance(time, Time) or time.scale != "utc":
        raise ValueError("Expected astropy.time.Time in UTC")
    if (
        time.ndim > 1
        or not time.size
        or time.mask.any()
        or not np.isfinite(time.jd).all()
    ):
        raise ValueError("Expected an unmasked UTC scalar or nonempty vector")
    values, metadata = _pygtide.predict(
        time.reshape(-1).copy(),
        _coordinate("latitude", latitude, u.deg, -90, 90),
        _coordinate("longitude", longitude, u.deg, -180, 180),
        _coordinate("height", height, u.m, -500, 5000),
    )
    if values.shape != (time.size,) or not np.isfinite(values).all():
        raise RuntimeError("Incomplete solid Earth tide prediction")
    correction = values.reshape(time.shape) * u.uGal
    correction.info.meta = metadata
    return correction
