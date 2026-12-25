"""Station gravity harmonics and the additive ocean tide loading correction."""

from cmath import isfinite
from dataclasses import dataclass
from importlib.metadata import version
from numbers import Complex, Real

import erfa
import numpy as np
from astropy import units as u
from astropy.time import Time

from ._earth_orientation import select_earth_orientation
from ._ocean_response import OceanLoadingResponse, gravity_response

__all__ = [
    "OceanLoadingHarmonics",
    "OceanLoadingResponse",
    "eot20_harmonics",
    "gravity_response",
    "ocean_loading",
]

_WAVES = {"Q1", "O1", "P1", "K1", "N2", "M2", "S2", "K2", "MM", "MF", "SSA"}


@dataclass(frozen=True, kw_only=True)
class OceanLoadingHarmonics:
    """Prepared gravity response to ocean tides at one instrument location.

    Each complex coefficient describes the downward gravity effect of a
    single constituent at the sensor. It includes both the attraction of
    the water and the response of the loaded Earth. A change of location,
    height or loading model requires a new set of coefficients. The same
    set can be used for observations at different epochs.

    Parameters
    ----------
    point : str
        Station identifier used when preparing the loading solution.
    latitude_deg, longitude_deg : float
        WGS84 geodetic latitude in degrees north (±90) and longitude in
        degrees east (±180).
    height_above_sea_m : float
        Sensor elevation in metres above the water reference used for
        the attraction calculation. This can differ from ellipsoidal height.
    model, method : str
        Ocean atlas including its release, and the integration method
        including the Earth response used to prepare the coefficients.
    mass_policy : str
        Treatment of the water mass, for example "native" for unmodified
        atlas heights or "wet" for subtraction of the wet-area mean.
    constituents : tuple of str
        Distinct names in coefficient order. Select one or more of Q1, O1,
        P1, K1, N2, M2, S2, K2, MM, MF and SSA. Use SSA for the solar
        semiannual constituent Ssa. Its coefficient can include seasonal
        effects depending on the atlas. Long-period terms are evaluated
        only when supplied.
    coefficients_uGal : tuple of complex
        One finite gravity coefficient per constituent, in µGal. For
        amplitude A and Greenwich phase lag g, use A exp(−i g). Equivalently,
        the coefficient is C − i S for cosine and sine terms C and S.
        Ocean elevations and displacement coefficients cannot be used here.
    recorded_elevation_m : float, optional
        Elevation expected in the instrument record, in metres. When
        omitted the expected elevation is ``height_above_sea_m``.
    source_sha256 : tuple of (str, str), optional
        Source names and SHA-256 digests recorded during preparation or
        import. For gravity BLQ, the digest covers the whole input file.

    Raises
    ------
    ValueError
        If the station description, coordinates, harmonics or digests
        are incomplete or inconsistent.

    Examples
    --------
    Construct a synthetic station with two gravity harmonics.

    >>> from gmeterpy.models.ocean_loading import OceanLoadingHarmonics
    >>> station = OceanLoadingHarmonics(
    ...     point="A", latitude_deg=48, longitude_deg=15, height_above_sea_m=250,
    ...     model="Synthetic", method="Example", mass_policy="native",
    ...     constituents=("M2", "K1"), coefficients_uGal=(1.25 - 0.75j, -0.4 + 0.2j),
    ... )
    """

    point: str
    latitude_deg: float
    longitude_deg: float
    height_above_sea_m: float
    model: str
    method: str
    mass_policy: str
    constituents: tuple[str, ...]
    coefficients_uGal: tuple[complex, ...]
    recorded_elevation_m: float | None = None
    source_sha256: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        for label in (self.point, self.model, self.method, self.mass_policy):
            if not isinstance(label, str) or not label.strip():
                raise ValueError("Expected station, atlas, method and mass policy")

        _check_geometry(
            self.latitude_deg,
            self.longitude_deg,
            self.height_above_sea_m,
            self.recorded_elevation_m,
        )

        names = self.constituents
        if (
            not isinstance(names, tuple)
            or not names
            or not all(isinstance(name, str) and name in _WAVES for name in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("Expected distinct, supported ocean constituents")
        values = self.coefficients_uGal
        if (
            not isinstance(values, tuple)
            or len(values) != len(names)
            or not all(_finite(z, Complex) for z in values)
        ):
            raise ValueError("Expected one finite gravity coefficient per constituent")

        if not isinstance(self.source_sha256, tuple) or any(
            not isinstance(pair, tuple) or len(pair) != 2 for pair in self.source_sha256
        ):
            raise ValueError("Expected pairs of source names and SHA-256 digests")
        for source, digest in self.source_sha256:
            if not isinstance(source, str) or not source.strip():
                raise ValueError("Expected a source name")
            _check_digest(digest)
        if len(dict(self.source_sha256)) != len(self.source_sha256):
            raise ValueError("Duplicate source name")


def _finite(value, kind):
    return isinstance(value, kind) and not isinstance(value, bool) and isfinite(value)


def _check_geometry(latitude, longitude, height, recorded_elevation):
    geometry = (latitude, longitude, height)
    if recorded_elevation is not None:
        geometry += (recorded_elevation,)
    if not all(_finite(value, Real) for value in geometry):
        raise ValueError("Expected finite station coordinates and elevations")
    if abs(latitude) > 90 or abs(longitude) > 180:
        raise ValueError("Station latitude or longitude outside WGS84 bounds")


def _check_digest(value):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("Expected a SHA-256 digest")


def eot20_harmonics(
    source,
    *,
    point,
    latitude_deg,
    longitude_deg,
    height_above_sea_m,
    recorded_elevation_m=None,
):
    """Calculate ten ocean loading gravity harmonics for an inland station.

    Supply the EOT20 ocean height grids once per sensor location. The
    resulting station can be reused at different epochs with `ocean_loading`
    or exported as gravity BLQ with `gmeterpy.io.BLQTable.from_gravity`.

    Parameters
    ----------
    source : str or path-like
        Local EOT20 v1.0.0 distribution [1]_. Pass the complete EOT20.zip,
        its ocean_tides.zip member or the extracted directory containing
        the individual NetCDF-4 ocean tide files. Reading the complete
        archive uses about 1.2 GB of temporary disk space.
    point : str
        Single-line station identifier for the result and BLQ record.
        Omit commas, the BLQ position marker ``lon/lat`` and the comment
        prefix ``$$``.
    latitude_deg, longitude_deg : float
        WGS84 latitude in degrees north (±66) and longitude in degrees
        east (±180). The geodetic angles locate the station on the sphere.
    height_above_sea_m : float
        Nonnegative sensor height in metres above the water surface used
        for direct attraction. This can differ from ellipsoidal height.
    recorded_elevation_m : float, optional
        Elevation in the instrument record, in metres. By default the
        GABL provider expects the sensor height. This check is independent
        of the attraction calculation and is not stored in BLQ.

    Returns
    -------
    OceanLoadingHarmonics
        Downward gravity effects in µGal for Q1, O1, P1, K1, N2, M2, S2,
        K2, Mm and Mf. Each coefficient is A exp(−i g) for amplitude A
        and Greenwich lag g. The result includes SHA-256 digests of the
        ten grids and the two load Love number tables.

    Raises
    ------
    ValueError
        If the station or grids are invalid, the latitude is outside the
        supported range or a nonzero ocean node lies within 90 km.
    OSError
        If the grids or response tables cannot be read or temporary
        storage is unavailable.

    Notes
    -----
    Use only at independently known inland sites. The 90 km screen
    reserves 80 km for unresolved local attraction and 10 km for the
    half-diagonal of a grid cell. It tests grid support, not shoreline
    distance. The latitude limit follows the EOT20 altimetry domain [2]_.

    The convolution retains native water heights and their mean. It uses
    spherical cell areas on a 6,371 km sphere with half weights at both
    copies of the Greenwich meridian. Direct attraction uses the sensor
    height. The elastic term uses the surface Wang PREM response from
    `gravity_response` (CE frame, water density 1,027 kg/m³). We sum the
    constant high-degree tail analytically and taper the remaining series
    from degree 8,192 to 16,384. Seasonal Sa and Ssa are omitted. No minor
    constituents are inferred.

    References
    ----------
    .. [1] EOT20 data, https://doi.org/10.17882/79489
    .. [2] Hart-Davis et al. (2021), https://doi.org/10.5194/essd-13-3869-2021

    Examples
    --------
    With a local copy of the distribution, prepare a station for the GABL
    command's ``--ocean-blq`` option.

    >>> from gmeterpy.models.ocean_loading import eot20_harmonics
    >>> from gmeterpy.io import BLQTable, write_blq
    >>> site = eot20_harmonics(  # doctest: +SKIP
    ...     "EOT20.zip", point="A", latitude_deg=48, longitude_deg=15,
    ...     height_above_sea_m=250,
    ... )
    >>> write_blq("A.blq", BLQTable.from_gravity(site))  # doctest: +SKIP
    """
    if (
        not isinstance(point, str)
        or not point
        or point.strip() != point
        or point.startswith("$$")
        or "," in point
        or "lon/lat" in point.lower()
        or point.splitlines() != [point]
    ):
        raise ValueError("Expected a single-line station name suitable for BLQ")

    _check_geometry(
        latitude_deg, longitude_deg, height_above_sea_m, recorded_elevation_m
    )
    if abs(latitude_deg) > 66:
        raise ValueError("EOT20 station latitude must be within ±66°")
    if height_above_sea_m < 0:
        raise ValueError("Expected a nonnegative sensor height above sea level")

    from . import _eot20

    values, sources = _eot20.integrate(
        source, float(latitude_deg), float(longitude_deg), float(height_above_sea_m)
    )
    return OceanLoadingHarmonics(
        point=point,
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
        height_above_sea_m=height_above_sea_m,
        recorded_elevation_m=recorded_elevation_m,
        model="EOT20 v1.0.0",
        method="Spherical convolution with Wang PREM and finite-height attraction",
        mass_policy="native",
        constituents=_eot20.WAVES,
        coefficients_uGal=values,
        source_sha256=sources,
    )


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
        constituent names, prediction software and Earth orientation data.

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
    return correction
