"""Process a GABL occupation from binary drops through the final estimate."""

import math
from numbers import Real
from pathlib import Path

import numpy as np
from thegeodesy import u

from gmeterpy.io import read_blq, read_prolet
from gmeterpy.io.prolet import PROLET_OCEAN_MODES
from gmeterpy.meters.freefall.drop import DROP_MODELS
from gmeterpy.meters.freefall.fsol import LIGHT_SAMPLING
from gmeterpy.models.ocean_loading._admittance import (
    ADMITTANCE_MODES,
    resolve_admittance,
)
from gmeterpy.models.polar_motion import get_polar_motion

from . import corrections
from ._pressure import FACTOR
from .core import GROUPS, GABLProject

_IERS = ("final", "rapid", "predicted")
CHOICES = {
    "tide_model": ("prolet", "pygtide"),
    "prolet_ocean": PROLET_OCEAN_MODES,
    "polar_model": ("legacy", "iers"),
    "tide_iers": _IERS,
    "ocean_iers": _IERS,
    "ocean_admittance": ADMITTANCE_MODES,
    "polar_iers": _IERS,
    "drop_model": DROP_MODELS,
    "light_sampling": LIGHT_SAMPLING,
    "reject_by": GROUPS,
    "mean_by": GROUPS,
}


def _check_choices(**options):
    """Reject unsupported Python settings before selecting any model."""
    for key, value in options.items():
        if value is None and key not in (
            "tide_model",
            "polar_model",
            "drop_model",
            "reject_by",
            "mean_by",
        ):
            continue
        if value not in CHOICES[key]:
            raise ValueError(f"Invalid {key}: {value!r}")


def _blq_admittance(ocean_blq, tide_model, tide, **options):
    """Check the BLQ options before opening any of the input files."""
    if ocean_blq is None:
        for key, value in options.items():
            if value is not None:
                raise ValueError(f"--{key.replace('_', '-')} requires --ocean-blq")
        return None

    if tide_model == "pygtide" and tide is not None:
        raise ValueError(
            "with PyGTide choose either --tide or --ocean-blq for ocean loading"
        )
    if not ocean_blq.is_file():
        raise ValueError(f"BLQ file not found: {ocean_blq}")
    return options["ocean_admittance"] or "auto"


def _station_geometry(tide_model, polar_model, height):
    """Build the shared station arguments for PyGTide and geocentric polar motion."""
    if tide_model != "pygtide" and polar_model != "iers":
        return None

    if height is None or not math.isfinite(height):
        raise ValueError("supply a finite --ellipsoidal-height in metres")
    if tide_model == "pygtide" and not -500 <= height <= 5000:
        raise ValueError(
            "PyGTide requires --ellipsoidal-height between -500 and 5000 m"
        )

    return dict(
        time="time",
        latitude="lat",
        longitude="lon",
        ellipsoidal_height=height * u.m,
    )


def _check_prolet_ocean(tide_model, prolet_ocean, ocean_blq):
    """Require an explicit loading declaration when using PROLET BODY."""
    if tide_model == "pygtide":
        if prolet_ocean is not None:
            raise ValueError("--prolet-ocean applies only to PROLET BODY")
    elif ocean_blq is not None and prolet_ocean != "separate":
        raise ValueError(
            "PROLET BODY with --ocean-blq requires --prolet-ocean separate. "
            "First confirm that BODY excludes ocean loading."
        )
    elif prolet_ocean is None:
        raise ValueError(
            "Declare --prolet-ocean embedded if BODY includes loading or separate "
            "if it excludes loading. Use replay only to reproduce the historical "
            "BODY and Ocean pair, which may count loading twice."
        )


def _blq_harmonics(path, station, height, recorded_elevation, admittance):
    """Select and validate one gravity solution before fitting the drops."""
    table = read_blq(path)
    if "gravity_up" not in table.components:
        raise ValueError("--ocean-blq requires a gravity or gravity+tilt table")
    if len(table.stations) > 1 and station is None:
        raise ValueError("Select a BLQ station with --ocean-station NAME")
    if height is None and any(
        site.height_m is None and station in (None, site.name)
        for site in table.stations
    ):
        raise ValueError("Supply --ocean-height M for a BLQ station without height")

    harmonics = table.gravity_harmonics(
        station,
        height_above_sea_m=height,
        recorded_elevation_m=recorded_elevation,
    )
    resolve_admittance(harmonics.constituents, admittance)
    return harmonics


def _apply_polar_motion(project, polar_model, polar_iers, geometry):
    """Replace the polar correction or update the historical pole columns."""
    if polar_model == "iers":
        project.set_correction(
            "c_polar",
            corrections.polar_motion,
            **geometry,
            earth_orientation=polar_iers or "final",
        )
    else:
        xp, yp = get_polar_motion(project.time, earth_orientation=polar_iers or "final")
        project.add_quantity_column("xp", xp)
        project.add_quantity_column("yp", yp)


def _source_notes(project):
    """Report the light sampling, station solution and actual IERS quality."""
    schema = project.metadata("c_dop")["schema"]
    yield f"c_dop uses {schema.upper()} sampling."

    for name in ("c_tide", "c_ocean", "c_polar"):
        if name not in project.corrections:
            continue
        metadata = project.metadata(name)
        if name == "c_polar" and not (metadata or {}).get("earth_orientation"):
            metadata = project.metadata("xp")
        if not metadata or "earth_orientation" not in metadata:
            continue

        if name == "c_ocean":
            yield (
                f"c_ocean uses BLQ station {metadata['point']!r}, "
                f"model {metadata['model']}, sensor height "
                f"{metadata['height_above_sea_m']:g} m, "
                f"water mass policy {metadata['mass_policy']}, "
                f"waves {', '.join(metadata['constituents'])}."
            )
            yield f"BLQ SHA-256 {metadata['source_sha256']['blq']}"
            if metadata["requested_admittance"] == "auto":
                yield (f"Automatic ocean admittance selected {metadata['admittance']}.")
            if metadata["admittance"] != "off":
                yield (
                    f"Ocean admittance {metadata['admittance']}, "
                    f"{metadata['line_count']} lines, {metadata['potential_catalogue']}, "
                    f"{metadata['nodal']}."
                )
                if metadata["ssa_inferred"]:
                    yield "Ssa inferred from the supplied long periods."

        status = metadata["earth_orientation"]["status"]
        yield f"{name} uses {status} IERS data."


def process_project(
    path,
    *,
    station="",
    station_id="0000",
    lat=None,
    lon=None,
    elev=None,
    ellipsoidal_height=None,
    timezone=0.0,
    baro_factor=0.3,
    tide=None,
    tide_model="prolet",
    prolet_ocean=None,
    ocean_blq=None,
    ocean_admittance=None,
    ocean_station=None,
    ocean_height=None,
    ocean_recorded_elevation=None,
    polar_model="legacy",
    tide_iers=None,
    ocean_iers=None,
    polar_iers=None,
    tdb=0,
    tda=0,
    sigma=3.0,
    reject_by="series",
    mean_by="series",
    andrews_sessions=False,
    andrews_occupation=False,
    drop_model="OLS",
    light_sampling=None,
    progress=False,
    notify=None,
):
    """Reduce one directory of GABL sessions to a gravity estimate in memory.

    Fit the binary drops and apply the selected corrections. By default,
    screen corrected gravity and combine group means. Either Andrews
    option fits corrected drops directly before automatic screening.

    Parameters
    ----------
    path : str or path-like
        Observation directory containing session files (``seance.ini``)
        and numbered series of binary drops for one station.
    station : str, optional
        Override all station names. The default empty string keeps the
        session names for the station consistency check.
    station_id : str, optional
        Station identifier for every drop (default ``"0000"``).
    lat, lon : float, optional
        Override geodetic latitude in degrees north and longitude in
        degrees east. By default use the recorded coordinates.
    elev : float, optional
        Override the recorded elevation above sea level in metres used
        for the pressure correction and the BLQ elevation check.
    ellipsoidal_height : float, optional
        WGS84 ellipsoidal height in metres. Required for geocentric polar motion
        and for PyGTide, which accepts heights from -500 to 5000 m.
    timezone : float, optional
        Instrument time minus UTC in hours (default 0). This finite
        offset is subtracted from each recorded drop time.
    baro_factor : float or pint.Quantity, optional
        Finite signed scalar multiplying observed minus normal pressure.
        Bare numbers use µGal/mmHg (default 0.3). To use 0.3 µGal/hPa,
        pass ``0.3 * u.uGal / u.hPa`` with ``u`` from thegeodesy.
        This gives about 0.39997 µGal/mmHg. The readings are unchanged.
        Use `GABLProject.revise_pressure` for calibrated observations
        or a coefficient with uncertainty.
    tide : str or path-like, optional
        UTC PROLET file covering all drops. Required for PROLET BODY.
        With PyGTide only the Ocean column is used.
    tide_model : {"prolet", "pygtide"}, optional
        Solid Earth tide source (default ``"prolet"``).
    prolet_ocean : {"embedded", "separate", "replay"}, optional
        Required only for PROLET BODY. Choose ``"embedded"`` if BODY includes
        loading or ``"separate"`` to add Ocean or a BLQ prediction to BODY.
        Historical ``"replay"`` adds Ocean even if BODY already includes
        loading and can count the effect twice.
    ocean_blq : str or path-like, optional
        Gravity or gravity+tilt BLQ file in place of the Ocean column.
        With PyGTide, omitting both files omits ocean loading.
    ocean_admittance : {"auto", "off", "short", "full"}, optional
        BLQ interpolation mode. The default for BLQ is ``"auto"``, which
        selects the expansion supported by the supplied waves.
    ocean_station : str, optional
        Exact BLQ label. Required for a file with multiple stations.
    ocean_height : float, optional
        Sensor height above the water reference in metres if absent
        from the BLQ file.
    ocean_recorded_elevation : float, optional
        Expected GABL elevation in metres when it differs from the BLQ
        height. This check leaves the pressure correction unchanged.
    polar_model : {"legacy", "iers"}, optional
        Use the historical station geometry (default) or geocentric
        geometry with ellipsoidal height. Both use installed IERS poles.
    tide_iers, ocean_iers, polar_iers : {"final", "rapid", "predicted"}, optional
        Data permitted for PyGTide, BLQ and either polar model respectively.
        Each defaults to final IERS B. Rapid admits observed IERS A data
        and predicted also admits forecasts. Set only for active models.
        Dates outside the installed coverage raise an error.
    tdb, tda : int, optional
        Nonnegative initial and final sample counts to discard per drop
        (both zero by default). Retain at least four samples. Elapsed
        time starts at the first retained crossing. The UTC epoch of
        the drop is unchanged.
    sigma : float, optional
        Positive finite screening limit in population standard deviations
        (default 3). Drops on the limits are retained.
    reject_by, mean_by : {"series", "seance", "azimuth"}, optional
        Independent grouping for screening and averaging. Both default
        to series within each session and azimuth.
    andrews_sessions : bool, optional
        Fit Andrews' wave to each session separately (default False).
        Both Andrews options bypass automatic screening and require the
        default ``sigma``, ``reject_by`` and ``mean_by`` settings.
    andrews_occupation : bool, optional
        Combine Andrews session estimates from opposing azimuths into
        one occupation (default False). Leave ``andrews_sessions`` false.
        For custom calibration inputs, call `GABLProject.andrews_occupation`
        on a fitted project.
    drop_model : {"OLS", "RLM"}, optional
        Fit each trajectory by ordinary least squares (default) or
        robust linear regression.
    light_sampling : {"esd", "est"} or None, optional
        Sampling for the finite-speed-of-light correction. By default
        ordinary least squares uses equally spaced distances (``"esd"``).
        Robust fits retain the historical equal-time approximation
        (``"est"``). Select ``"est"`` to replay earlier OLS reductions.
    progress : bool, optional
        Show fitting progress on standard error (default False).
    notify : callable, optional
        Receive one string per loading, source or direction diagnostic
        in processing order. By default no messages are sent.

    Returns
    -------
    GABLProject, AndrewsSessions or AndrewsOccupation
        With ``andrews_sessions=True``, return the session statistics and
        drop weights from `GABLProject.andrews_sessions`. With
        ``andrews_occupation=True``, return `GABLProject.andrews_occupation`
        results including the occupation weights and uncertainty estimates.
        Otherwise return the processed project described below.

        ``data`` contains one row per drop indexed by UTC, with signed
        corrections, downward-positive gravity in µGal and acceptance
        flags. ``inventory`` links all drops, including rejections, to
        their original binary files and session headers. ``group_means``
        contains one row per averaging group.
        ``occupation.final`` contains the single occupation estimate
        (``g_result``) and its standard error (``err``), both in µGal.

    Raises
    ------
    ValueError
        If settings conflict, drops are missing or inconsistent, corrections
        lack coverage, or the accepted drops cannot form an estimate.
    OSError
        If an input cannot be read.
    RuntimeError
        If a correction model is unavailable or a robust drop fit fails to converge.

    Notes
    -----
    The GABL counter records times at fixed distance increments. The
    ``c_dop`` term assumes a beam splitter below the falling reflector
    and uncorrected reception times. Both sampling formulas assume equal
    observation weights. See `~gmeterpy.meters.freefall.finite_speed_of_light_correction`.

    PROLET supplies downward effects. BLQ gravity is positive upward with
    Greenwich phase lags. Both are converted to additive corrections
    before screening. See `process_occupation` for the default weighting
    of groups and opposing azimuths. For a robust occupation, sessions
    within an azimuth receive inverse H1 variance weights. Opposing
    azimuths and complete pairs receive equal weights.

    No reports or plots are written and the working directory is unchanged.
    Both polar models use the installed IERS files without downloading
    updates or extrapolating coordinates.

    Examples
    --------
    Reduce the sessions in ``sessions/`` with gravity harmonics from
    ``station.blq``. Here the ellipsoidal height is 295 m and the
    elevation recorded in the session headers is 250 m.

    .. code-block:: python

        from gmeterpy.meters.gabl import process_project

        project = process_project(
            "sessions",
            tide_model="pygtide",
            polar_model="iers",
            ellipsoidal_height=295,
            ocean_blq="station.blq",
            ocean_recorded_elevation=250,
        )
        final = project.occupation.final.iloc[0]
        print(final.g_result, final.err, final.accepted, final.rejected)

    Test a pressure revision of +2 mmHg on a copy. The atmospheric
    correction updates when the pressure changes. Reuse the fitted drops,
    screening limit and grouping to compare the two estimates in µGal.

    .. code-block:: python

        from thegeodesy import u

        revised = project.copy()
        pressure = revised.quantity("pres") + 2 * u.mmHg
        revised.add_quantity_column("pres", pressure)
        revised.reprocess()
        print(revised.occupation.final.g_result.item() - final.g_result)
    """
    path = Path(path)
    if tide is not None:
        tide = Path(tide)
    if ocean_blq is not None:
        ocean_blq = Path(ocean_blq)

    if isinstance(baro_factor, u.Quantity):
        if baro_factor.ndim or not baro_factor.is_compatible_with(FACTOR):
            raise ValueError(
                "Expected a scalar baro_factor in acceleration per pressure"
            )
        # Convert in binary64 even when the input uses a narrow dtype.
        magnitude = baro_factor.magnitude
        if np.ma.is_masked(magnitude) or magnitude.dtype.kind not in "iuf":
            raise ValueError("Expected a real scalar baro_factor")
        baro_factor = float(
            u.Quantity(float(magnitude), baro_factor.units).m_as(FACTOR)
        )
    if (
        isinstance(baro_factor, bool)
        or not isinstance(baro_factor, Real)
        or not math.isfinite(baro_factor)
    ):
        raise ValueError("Expected a finite scalar baro_factor")

    if not isinstance(andrews_sessions, bool):
        raise ValueError("andrews_sessions must be a boolean")
    if not isinstance(andrews_occupation, bool):
        raise ValueError("andrews_occupation must be a boolean")
    if andrews_sessions and andrews_occupation:
        raise ValueError("Choose either andrews_sessions or andrews_occupation")
    if (andrews_sessions or andrews_occupation) and (
        sigma != 3.0 or reject_by != "series" or mean_by != "series"
    ):
        raise ValueError(
            "Andrews sessions and occupations cannot use custom sigma, reject_by or mean_by"
        )

    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("--sigma must be finite and positive")

    _check_choices(
        tide_model=tide_model,
        polar_model=polar_model,
        prolet_ocean=prolet_ocean,
        tide_iers=tide_iers,
        ocean_iers=ocean_iers,
        polar_iers=polar_iers,
        ocean_admittance=ocean_admittance,
        drop_model=drop_model,
        light_sampling=light_sampling,
        reject_by=reject_by,
        mean_by=mean_by,
    )
    if tide_model == "prolet" and tide is None:
        raise ValueError("supply --tide FILE or select --tide-model pygtide")
    if tide is not None and not tide.is_file():
        raise ValueError(f"PROLET file not found: {tide}")
    if tide_iers and tide_model != "pygtide":
        raise ValueError("--tide-iers requires --tide-model pygtide")

    ocean_admittance = _blq_admittance(
        ocean_blq,
        tide_model,
        tide,
        ocean_admittance=ocean_admittance,
        ocean_station=ocean_station,
        ocean_height=ocean_height,
        ocean_recorded_elevation=ocean_recorded_elevation,
        ocean_iers=ocean_iers,
    )
    geometry = _station_geometry(tide_model, polar_model, ellipsoidal_height)
    if not math.isfinite(timezone):
        raise ValueError("--timezone must be a finite number of hours")
    if not path.is_dir():
        raise ValueError(f"GABL directory not found: {path}")

    _check_prolet_ocean(tide_model, prolet_ocean, ocean_blq)

    harmonics = None
    if ocean_blq is not None:
        harmonics = _blq_harmonics(
            ocean_blq,
            ocean_station,
            ocean_height,
            ocean_recorded_elevation,
            ocean_admittance,
        )

    meta = {"sid": station_id, "baro_factor": float(baro_factor)}
    # Preserve session labels for the single-station check unless overridden.
    if station:
        meta["station"] = station
    if lat is not None:
        meta["lat"] = lat
    if lon is not None:
        meta["lon"] = lon
    if elev is not None:
        meta["height"] = elev

    project = GABLProject.load(path, add_to_meta=meta, timezone=timezone)
    if not project.get_drops(accepted=False):
        raise ValueError(f"No GABL drops found in {path}")
    project.proc_drops(
        tdb, tda, model=drop_model, light_sampling=light_sampling, progress=progress
    )

    if tide_model == "pygtide":
        project.set_correction(
            "c_tide",
            corrections.solid_earth_tide,
            **geometry,
            earth_orientation=tide_iers or "final",
        )
    else:
        body = read_prolet(tide, "solid", ocean_loading=prolet_ocean)
        project.set_correction("c_tide", body)

    if notify is not None:
        if prolet_ocean == "replay":
            notify(
                "Historical PROLET replay uses BODY and Ocean together. "
                "This may count ocean loading twice."
            )
        elif prolet_ocean == "separate":
            notify("PROLET BODY declared to exclude ocean loading.")
        elif prolet_ocean == "embedded":
            notify("Ocean loading included in PROLET BODY only.")
        elif tide is None and harmonics is None:
            notify("Ocean loading omitted. Supply --ocean-blq FILE or --tide FILE.")

    if harmonics is not None:
        project.set_correction(
            "c_ocean",
            corrections.ocean_loading,
            time="time",
            latitude="lat",
            longitude="lon",
            elevation="height",
            harmonics=harmonics,
            earth_orientation=ocean_iers or "final",
            admittance=ocean_admittance,
        )
    elif tide is not None and prolet_ocean != "embedded":
        project.set_correction("c_ocean", read_prolet(tide, "ocean"))

    _apply_polar_motion(project, polar_model, polar_iers, geometry)

    if notify is not None:
        for note in _source_notes(project):
            notify(note)

    if andrews_sessions:
        return project.andrews_sessions()
    if andrews_occupation:
        return project.andrews_occupation()

    project.reprocess(sigma=sigma, reject_by=reject_by, mean_by=mean_by)

    if notify is not None:
        for note in project._set._direction_notes():
            notify(note)

    return project
