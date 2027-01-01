"""Predict gravity corrections from station harmonics at UTC epochs."""

from importlib.metadata import version

import numpy as np
from thegeodesy import __version__ as geodesy_version
from thegeodesy import u
from thegeodesy.celestial import fes_arguments
from thegeodesy.earth import synthesise_constituents
from thegeodesy.referencing import Epoch

from gmeterpy.models.measurement import Measurement

from .._iers import installed_orientation
from . import _admittance
from ._harmonics import MAJOR, OceanLoadingHarmonics


def _fes_arguments(ut1_mjd, tt_minus_ut1, constituents):
    """Return pyTMD arguments for the wider gauge fitting spectrum."""
    from pyTMD.constituents import arguments

    return arguments(
        ut1_mjd,
        [name.lower() for name in constituents],
        deltat=tt_minus_ut1,
        corrections="FES",
    )


def _supplied(ut1, delta, waves, coefficients):
    """Predict the additive correction from FES-modulated waves in µGal."""
    arguments = fes_arguments(ut1, ut1 + delta, waves=waves)
    downward = synthesise_constituents(
        coefficients * u.uGal,
        arguments.phasors,
        waves=waves,
        phasor_waves=arguments.waves,
    )
    return -downward.magnitude


def _predict(ut1, delta, harmonics, admittance):
    """Evaluate station harmonics at UT1 MJDs with TT minus UT1 in days.

    Return additive corrections in µGal, line count, nodal convention and
    the potential catalogue digest when expanding the supplied waves.
    """
    digest = None
    waves = harmonics.constituents
    coefficients = np.asarray(harmonics.coefficients_uGal, dtype=complex)
    if admittance == "off":
        values = _supplied(ut1, delta, waves, coefficients)
        line_count = len(waves)
        nodal = "FES"
    else:
        values, line_count, digest = _admittance.predict(
            ut1, ut1 + delta, harmonics, admittance
        )
        nodal = "explicit satellites"

        # Only unexpanded long periods still need the FES nodal factors.
        keep = [i for i, wave in enumerate(waves) if wave not in MAJOR]
        if admittance == "short" and keep:
            long_period = tuple(waves[i] for i in keep)
            values += _supplied(ut1, delta, long_period, coefficients[keep])
            line_count += len(keep)
            nodal = "explicit satellites, FES for long periods"

    return values, line_count, nodal, digest


def ocean_loading(time, harmonics, *, earth_orientation="final", admittance="off"):
    """Predict the additive ocean tide loading correction at a prepared station.

    Add this correction once to downward-positive gravity observations.
    The harmonics already contain the spatial response at the station.
    By default only the supplied constituents contribute. Optionally infer
    additional lines from their complex gravity response per metre of
    tide-generating potential height. No atlas or network access is needed.
    The solid Earth tide and polar motion are separate.

    Parameters
    ----------
    time : thegeodesy.referencing.Epoch
        Unmasked UTC epoch or nonempty one-dimensional array. Repeated,
        irregular and unordered epochs and UTC leap seconds are supported.
    harmonics : OceanLoadingHarmonics
        Station gravity coefficients in µGal with Greenwich phase lags.
    earth_orientation : {'final', 'rapid', 'predicted'}, optional
        Use final IERS B UT1 data by default. Allow observed IERS A data
        with 'rapid' and additionally forecasts with 'predicted'. Both UTC
        midnights bracketing each epoch must be covered by the installed
        tables. Final values take precedence wherever available.
    admittance : {'off', 'auto', 'short', 'full'}, optional
        Use only the supplied waves with FES nodal modulation by default.
        Both expansion modes require Q1, O1, P1, K1, N2, M2, S2 and K2.
        With 'short', expand these eight waves to 154 diurnal and 109
        semidiurnal lines. Keep any supplied Mm, Mf and Ssa with their
        original FES modulation. With 'full', also expand the long periods
        to 79 lines, giving 342 in total. This requires at least one of
        Mm, Mf or Ssa. An explicit zero is a supplied response.
        Select 'auto' to follow the GABL convention. Use 'full' when
        all eight principal waves and a long period are available,
        'short' with the eight alone and 'off' if any are missing.
        Explicit 'short' and 'full' requests reject insufficient inputs.

    Returns
    -------
    gmeterpy.models.Measurement
        Signed correction in µGal in the shape and order of `time`.
        Its ``metadata`` identifies the effect as ``ocean_tide_loading``
        and records station geometry, loading conventions,
        supplied coefficients, the requested mode (``requested_admittance``),
        the mode used (``admittance``), total line count, Earth
        orientation policy, the IERS data actually used and source
        credits. The ``prediction`` field lists the packages and versions
        used for wave prediction. Expanded predictions identify the
        potential catalogue, its SHA-256 digest and whether Ssa was
        inferred. Preparation hashes declared in a BLQ file remain
        separate from the computed digests of the file and prediction
        inputs.

    Raises
    ------
    TypeError
        If `harmonics` is not a prepared station solution.
    ValueError
        If UTC epochs, coverage, an input checksum or either prediction
        option is invalid, or an expansion lacks the required waves.
    RuntimeError
        If prediction is incomplete or the UTC table changes during use.
    OSError
        If IERS or catalogue files cannot be read or pyTMD cannot create
        its cache.

    Notes
    -----
    For each complex downward coefficient z, the effect is the real part
    of z f exp(i (G + u)). The correction is the negative sum of these
    effects. For unexpanded waves thegeodesy supplies the Greenwich
    arguments G and FES nodal factors f and u using UT1 for Earth
    rotation and TT for ephemeris time, following the FES convention
    in pyTMD [1]_.
    For SSA the argument is twice the mean longitude of the Sun in TT,
    with unit nodal amplitude and zero nodal phase. This convention for
    unexpanded waves is independent of the ocean atlas.

    Admittance interpolation [2]_, [3]_ uses the degree-two Hartmann and
    Wenzel potential [4]_ and anchor multipliers from pyTMD. The
    thegeodesy package computes the arguments, interpolates the
    admittances and sums the expanded lines. Sum signed heights at identical
    arguments, omit the permanent term and retain magnitudes of at least
    0.05 mm. Interpolate the real and imaginary parts of z divided by the
    absolute potential height separately in each frequency band. Use
    fixed frequencies from the change in ASTRO5 arguments over half a
    day centred on J2000. Four waves define a cubic spline with endpoint
    slopes from the nearest three waves. Two or three define straight
    segments. Outside the supplied frequencies hold the nearest value
    constant, including a band with just one wave.

    The phases use UT1 rotation and ASTRO5 longitudes in TT. The signed
    potential heights carry phase offsets of 180°, 90° and 0° respectively
    for long, diurnal and semidiurnal periods [5]_. Nodal satellites are
    explicit in expanded bands. Each supplied line enters once, without
    extra FES modulation. The spectrum excludes higher-degree forcing and
    overtides. Full expansion can infer seasonal and 18.6-year signals
    from just Mm and Mf. Consider whether this extrapolation is suitable
    for the station, especially if Ssa includes non-tidal effects.

    Expansion imports pyTMD, which creates its user cache directory.
    On a read-only home directory set ``PYTMD_CACHE_DIR`` to a writable
    directory before prediction.

    References
    ----------
    .. [1] pyTMD, https://pytmd.readthedocs.io/en/stable/api_reference/constituents.html
    .. [2] Wziontek et al. (2021), §3.3, https://doi.org/10.1007/s00190-020-01438-9
    .. [3] Agnew (2012), SPOTL, HARTID theory, https://escholarship.org/uc/item/954322pg
    .. [4] Hartmann and Wenzel (1995), https://doi.org/10.1029/95GL03324
           Table supplied by T. C. Sutterley and pyTMD contributors
           under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
    .. [5] Agnew (2008), https://iers-conventions.obspm.fr/content/supporting_material/chapter7/report_hardisp.pdf

    Examples
    --------
    >>> from thegeodesy.referencing import Epoch
    >>> from gmeterpy.models.ocean_loading import OceanLoadingHarmonics, ocean_loading
    >>> station = OceanLoadingHarmonics(
    ...     point="A", latitude_deg=48, longitude_deg=15, height_above_sea_m=250,
    ...     model="Synthetic", method="Example", mass_policy="native",
    ...     constituents=("M2", "K1"), coefficients_uGal=(1.25 - 0.75j, -0.4 + 0.2j),
    ... )
    >>> epochs = Epoch.from_iso(["2020-06-01T12:00:00", "2020-06-02T00:00:00"], scale="utc")
    >>> ocean_loading(epochs, station).quantity.magnitude.round(4).tolist()
    [-0.0339, -0.8534]

    Compare predictions using the same ten supplied coefficients.

    >>> from dataclasses import replace
    >>> waves = ("Q1", "O1", "P1", "K1", "N2", "M2", "S2", "K2", "MM", "MF")
    >>> site = replace(station, constituents=waves, coefficients_uGal=(0.1j,) * 10)
    >>> ocean_loading(epochs, site, admittance="short").metadata["line_count"]
    265
    >>> ocean_loading(epochs, site, admittance="full").metadata["line_count"]
    342
    >>> ocean_loading(epochs, site, admittance="auto").metadata["admittance"]
    'full'
    """
    if not isinstance(harmonics, OceanLoadingHarmonics):
        raise TypeError("Expected OceanLoadingHarmonics for one station")
    if (
        not isinstance(time, Epoch)
        or time.scale != "utc"
        or len(time.shape) > 1
        or not time.jd1.size
    ):
        raise ValueError("Expected an unmasked UTC scalar or nonempty vector")

    requested_admittance = admittance
    admittance = _admittance.resolve_admittance(harmonics.constituents, admittance)
    epochs = time if time.shape else time[None]
    table = installed_orientation(epochs, earth_orientation, component="ut1")
    rotation = table.rotation(epochs)
    inputs = table.inputs_sha256

    values, line_count, nodal, digest = _predict(
        rotation.mjd, rotation.tt_minus_ut1 / 86400, harmonics, admittance
    )
    if digest is not None:
        inputs["hw1995_tab.txt"] = digest

    if values.shape != (time.jd1.size,) or not np.isfinite(values).all():
        raise RuntimeError("Incomplete ocean loading prediction")

    correction = values.reshape(time.shape) * u.uGal
    predictors = []
    if admittance != "off":
        predictors.append("pyTMD " + version("pyTMD"))
    predictors.append("thegeodesy " + geodesy_version)

    metadata = {
        "effect": "ocean_tide_loading",
        "point": harmonics.point,
        "latitude_deg": float(harmonics.latitude_deg),
        "longitude_deg": float(harmonics.longitude_deg),
        "height_above_sea_m": float(harmonics.height_above_sea_m),
        "recorded_elevation_m": (
            None
            if harmonics.recorded_elevation_m is None
            else float(harmonics.recorded_elevation_m)
        ),
        "model": harmonics.model,
        "method": harmonics.method,
        "mass_policy": harmonics.mass_policy,
        "constituents": harmonics.constituents,
        "coefficients_uGal": tuple(
            (float(z.real), float(z.imag)) for z in harmonics.coefficients_uGal
        ),
        "phase": "Greenwich",
        "nodal": nodal,
        "requested_admittance": requested_admittance,
        "admittance": admittance,
        "ssa_inferred": admittance == "full" and "SSA" not in harmonics.constituents,
        "line_count": line_count,
        "prediction": ", ".join(predictors),
        "source_sha256": dict(harmonics.source_sha256),
        "earth_orientation_policy": earth_orientation,
        "earth_orientation": table.metadata,
        "inputs_sha256": inputs,
    }
    if admittance != "off":
        metadata["potential_catalogue"] = "HW1995"
    if harmonics.declared_sha256:
        metadata["declared_sha256"] = dict(harmonics.declared_sha256)
    if harmonics.max_extrapolation_km is not None:
        metadata["max_extrapolation_km"] = float(harmonics.max_extrapolation_km)
    if harmonics.attribution:
        metadata["attribution"] = harmonics.attribution
    return Measurement(correction, metadata)
