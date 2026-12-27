"""Tidal gravity predictions."""

import numpy as np
from astropy import units as u
from astropy.time import Time

from gmeterpy.models.measurement import Measurement

__all__ = ["solid_earth_tide"]


def _coordinate(name, value, unit, low, high):
    if not value.isscalar or not np.isrealobj(value) or getattr(value, "mask", False):
        raise ValueError(f"{name} must be a real, unmasked scalar")

    number = float(value.to_value(unit))
    if not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high} {unit}")

    return number


@u.quantity_input(latitude=u.deg, longitude=u.deg, height=u.m)
def solid_earth_tide(
    time, latitude, longitude, height, *, model="pygtide", earth_orientation="final"
):
    """Calculate the solid Earth tide correction at one observing station.

    Add the returned correction to gravity observations that still contain
    the solid Earth tide. A negative correction reduces the observed value.
    The resulting gravity is in the zero-tide system. The calculation leaves
    the observations and any existing corrections unchanged.

    Parameters
    ----------
    time : astropy.time.Time
        Observation epoch or nonempty one-dimensional array of epochs in
        UTC. Epochs may be irregular, repeated or out of order. Masked
        values and instants during a leap second are unsupported. See
        Notes for the time limits of the installed data.
    latitude : astropy.units.Quantity
        WGS84 geodetic latitude of the station, positive north. Supply one
        angle between -90 and 90 degrees, inclusive.
    longitude : astropy.units.Quantity
        WGS84 longitude of the station, positive east. Supply one angle
        between -180 and 180 degrees, inclusive.
    height : astropy.units.Quantity
        Height of the observation point above the WGS84 ellipsoid. Supply
        one length between -500 and 5000 metres, inclusive. Convert an
        orthometric height to ellipsoidal height before calling.
    model : {'pygtide'}, optional
        Prediction engine. The default and only supported value is
        ``'pygtide'``, which runs ETERNA PREDICT with the KSM03 catalogue.
    earth_orientation : {'final', 'rapid', 'predicted'}, optional
        The default, ``'final'``, requires final IERS B values of UT1 minus
        UTC. ``'rapid'`` also permits observed IERS A estimates after the last
        final row. ``'predicted'`` additionally permits IERS A forecasts.
        Later releases can revise rapid estimates and forecasts.

    Returns
    -------
    correction : gmeterpy.models.Measurement
        Signed correction in microgals (µGal). A scalar epoch gives a scalar
        correction. An array gives one value per epoch in the original order,
        including repetitions.

        ``correction.metadata`` contains the station coordinates, model
        version, tide convention, IERS release and coverage, SHA-256
        checksums of the input files and a list of prediction blocks.
        The Earth orientation status reports the least certain UT1 data
        used for the result. Each block records its own status, start
        time, duration, sampling interval and wave groups. Each group lists
        its lower and upper frequencies in cycles per mean solar day, its
        dimensionless gravimetric factor and its phase lead in degrees.

    Raises
    ------
    TypeError
        If a station coordinate is supplied without a unit.
    astropy.units.UnitsError
        If a coordinate has incompatible physical units.
    ValueError
        If the station, epochs, model or policy are invalid, a time table
        does not cover the calculation, the UTC offsets disagree, or a
        wave group has an unstable gravimetric factor.
    RuntimeError
        If the generated UT1 file, catalogue, wave groups or predicted time
        grid fail consistency checks, the worker exits unexpectedly, or a
        requested correction is missing or nonfinite.
    OSError
        If the temporary data directory or worker cannot be created.

    Notes
    -----
    **Sign and tide system.** PyGTide reports the periodic gravity effect
    positive downwards in nm/s². The additive correction in µGal is the
    negative of that value divided by ten, plus the direct permanent
    correction. The calculation excludes the zero-frequency catalogue
    lines and removes direct permanent attraction once with unit response.
    Permanent deformation remains in zero-tide gravity [3]_.

    **Response model.** The periodic KSM03 lines [1]_ are grouped into
    26 frequency bands. For each station and prediction interval, the
    strongest wave in each band sets the real DDW99 factor [2]_. The phase
    lead is zero. Near a harmonic node, a single factor can become unstable
    for the entire band. The calculation stops if the degree-mixing term
    equals or exceeds the main harmonic in absolute value.

    **Sampling.** A full UTC day without observations starts a new block.
    Each block spans at most 366 consecutive days. If all epochs in a block
    fall on the hour, the calculation samples the tide hourly. Otherwise it
    interpolates linearly between one-minute samples. Changing the block
    boundaries can change the dominant waves and the resulting corrections.

    **Time data.** The calculation uses the installed ``astropy-iers-data``
    files offline. It accepts UTC dates from 1 January 1972 up to, but
    excluding, the last midnight allowed by `earth_orientation`. The less
    certain of the two UT1 values bracketing a UTC day determines its
    status, including at the opening midnight. Bulletin A can start
    predicting UT1 and polar motion on different dates. Each sampled day
    also needs a preceding row. ETERNA's TT minus UTC must agree with
    ERFA throughout the grid. For forecasts, the last tabulated TAI minus
    UTC offset remains in effect until a new offset is specified.

    **Concurrent use.** Calls run serially in a reusable child process.
    ETERNA generates its UT1 file in a temporary directory alongside copies
    of the catalogue and time offsets. A change to the selected data starts
    a fresh worker. Normal interpreter shutdown removes the temporary files.

    Ocean loading, pole tide and length-of-day effects are separate
    corrections. Check the contents of any existing tide correction before
    replacing it. This function does not estimate model uncertainty.

    References
    ----------
    .. [1] Kudryavtsev (2004), https://doi.org/10.1007/s00190-003-0361-2
    .. [2] Dehant, Defraigne & Wahr (1999), https://doi.org/10.1029/1998JB900051
    .. [3] Wziontek et al. (2021), https://doi.org/10.1007/s00190-020-01438-9

    Examples
    --------
    Calculate two corrections at a station 100 m above the ellipsoid.

    >>> from astropy import units as u
    >>> from astropy.time import Time
    >>> from gmeterpy.models.tides import solid_earth_tide
    >>> epochs = Time(["2020-06-01T00:00:00", "2020-06-01T06:00:00"], scale="utc")
    >>> correction = solid_earth_tide(
    ...     epochs, latitude=45 * u.deg, longitude=12 * u.deg, height=100 * u.m
    ... )
    >>> correction.quantity.to_value(u.uGal).round(3).tolist()
    [-76.647, 11.821]

    For two equal observed values, the first correction decreases gravity
    and the second increases it. Keep the full precision until reporting.

    >>> observed = [981000000, 981000000] * u.uGal
    >>> corrected = observed + correction.quantity
    >>> corrected.to_value(u.uGal).round(3).tolist()
    [980999923.353, 981000011.821]
    >>> correction.metadata["blocks"][0]["step_s"]
    3600
    >>> correction.metadata["earth_orientation"]["source"]
    'IERS B'

    Allow rapid UT1 estimates while preserving final values for these dates.

    >>> result = solid_earth_tide(
    ...     epochs, 45 * u.deg, 12 * u.deg, 100 * u.m, earth_orientation="rapid"
    ... )
    >>> result.metadata["earth_orientation"]["status"]
    'final'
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

    from . import _pygtide

    values, metadata = _pygtide.predict(
        time.reshape(-1).copy(),
        _coordinate("latitude", latitude, u.deg, -90, 90),
        _coordinate("longitude", longitude, u.deg, -180, 180),
        _coordinate("height", height, u.m, -500, 5000),
        earth_orientation=earth_orientation,
    )

    if values.shape != (time.size,) or not np.isfinite(values).all():
        raise RuntimeError("Incomplete solid Earth tide prediction")

    correction = values.reshape(time.shape) * u.uGal
    return Measurement(correction, metadata)
