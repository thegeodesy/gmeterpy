"""Predict gravity corrections from station harmonics at UTC epochs."""

from importlib.metadata import version

import erfa
import numpy as np
from astropy import units as u
from astropy.time import Time

from .._earth_orientation import select_earth_orientation
from ._harmonics import OceanLoadingHarmonics


def _arguments(epochs, table, constituents):
    from pyTMD.constituents import arguments

    # UT1 − UTC jumps at a leap second. Interpolate the continuous UT1 − TAI
    # instead, preserving UTC leap seconds in the conversion to atomic time.
    ut1_tai = np.interp(epochs.mjd, table.mjd, table.ut1_utc - table.tai_utc)
    tai = erfa.utctai(epochs.jd1, epochs.jd2)
    day, fraction = erfa.taiut1(*tai, ut1_tai)
    ut1_mjd = (day - erfa.DJM0) + fraction
    tt_minus_ut1 = (32.184 - ut1_tai) / erfa.DAYSEC

    return arguments(
        ut1_mjd,
        [name.lower() for name in constituents],
        deltat=tt_minus_ut1,
        corrections="FES",
    )


def ocean_loading(time, harmonics, *, earth_orientation="final"):
    """Predict the additive ocean tide loading correction at a prepared station.

    Add this correction once to downward-positive gravity observations.
    The harmonics already contain the spatial response at the station.
    Prediction uses the supplied constituents alone and requires no atlas
    or network access. The solid Earth tide and polar motion are separate.

    Parameters
    ----------
    time : astropy.time.Time
        Unmasked UTC epoch or nonempty one-dimensional array. Repeated,
        irregular and unordered epochs and UTC leap seconds are supported.
    harmonics : OceanLoadingHarmonics
        Station gravity coefficients in µGal with Greenwich phase lags.
    earth_orientation : {'final', 'rapid', 'predicted'}, optional
        Use final IERS B UT1 data by default. Allow observed IERS A data
        with 'rapid' and additionally forecasts with 'predicted'. Both UTC
        midnights bracketing each epoch must be covered by the installed
        tables. Final values take precedence wherever available.

    Returns
    -------
    astropy.units.Quantity
        Signed correction in µGal in the shape and order of `time`.
        Its ``info.meta`` records station geometry, loading conventions,
        constituent names, prediction software, Earth orientation data
        and any source credits supplied by the station solution.

    Raises
    ------
    TypeError
        If `harmonics` is not a prepared station solution.
    ValueError
        If UTC epochs, coverage or the Earth orientation policy are invalid.
    RuntimeError
        If an input table changes during use or prediction is incomplete.
    OSError
        If the IERS files cannot be read or pyTMD cannot create its cache.

    Notes
    -----
    For each complex downward coefficient z, the effect is the real part
    of z f exp(i (G + u)). The correction is the negative sum of these
    effects. pyTMD supplies the Greenwich arguments G and FES nodal factors
    f and u using UT1 for Earth rotation and TT for ephemeris time [1]_.
    For SSA the argument is twice the mean longitude of the Sun in TT,
    with unit nodal amplitude and zero nodal phase. No minor waves are
    inferred. The FES nodal convention is independent of the atlas that
    supplied the ocean heights. On first import pyTMD
    creates its user cache directory. On a read-only home directory set
    ``PYTMD_CACHE_DIR`` to a writable directory before prediction.

    References
    ----------
    .. [1] pyTMD, https://pytmd.readthedocs.io/en/stable/api_reference/constituents.html

    Examples
    --------
    >>> from astropy.time import Time
    >>> from gmeterpy.models.ocean_loading import OceanLoadingHarmonics, ocean_loading
    >>> station = OceanLoadingHarmonics(
    ...     point="A", latitude_deg=48, longitude_deg=15, height_above_sea_m=250,
    ...     model="Synthetic", method="Example", mass_policy="native",
    ...     constituents=("M2", "K1"), coefficients_uGal=(1.25 - 0.75j, -0.4 + 0.2j),
    ... )
    >>> epochs = Time(["2020-06-01T12:00:00", "2020-06-02T00:00:00"], scale="utc")
    >>> ocean_loading(epochs, station).value.round(4).tolist()
    [-0.0339, -0.8534]
    """
    if not isinstance(harmonics, OceanLoadingHarmonics):
        raise TypeError("Expected OceanLoadingHarmonics for one station")
    if (
        not isinstance(time, Time)
        or time.scale != "utc"
        or time.ndim > 1
        or not time.size
        or time.mask.any()
        or not np.isfinite(time.jd).all()
    ):
        raise ValueError("Expected an unmasked UTC scalar or nonempty vector")

    epochs = time.reshape(-1)
    table = select_earth_orientation(epochs, earth_orientation, component="ut1")
    phase, factor, greenwich = _arguments(epochs, table, harmonics.constituents)
    phasors = factor * np.exp(1j * (np.deg2rad(greenwich) + phase))
    coefficients = np.asarray(harmonics.coefficients_uGal, dtype=complex)
    values = -(phasors @ coefficients).real
    if values.shape != (time.size,) or not np.isfinite(values).all():
        raise RuntimeError("Incomplete ocean loading prediction")

    correction = values.reshape(time.shape) * u.uGal
    correction.info.meta = {
        "point": harmonics.point,
        "latitude_deg": harmonics.latitude_deg,
        "longitude_deg": harmonics.longitude_deg,
        "height_above_sea_m": harmonics.height_above_sea_m,
        "recorded_elevation_m": harmonics.recorded_elevation_m,
        "model": harmonics.model,
        "method": harmonics.method,
        "mass_policy": harmonics.mass_policy,
        "constituents": harmonics.constituents,
        "coefficients_uGal": tuple(
            (float(z.real), float(z.imag)) for z in harmonics.coefficients_uGal
        ),
        "phase": "Greenwich",
        "nodal": "FES",
        "prediction": "pyTMD " + version("pyTMD"),
        "source_sha256": dict(harmonics.source_sha256),
        "earth_orientation": table.metadata,
        "inputs_sha256": table.inputs_sha256,
    }
    if harmonics.max_extrapolation_km is not None:
        correction.info.meta["max_extrapolation_km"] = harmonics.max_extrapolation_km
    if harmonics.attribution:
        correction.info.meta["attribution"] = harmonics.attribution
    return correction
