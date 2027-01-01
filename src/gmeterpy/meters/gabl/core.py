#!/usr/bin/env python

from contextlib import contextmanager
from copy import copy, deepcopy
from functools import partial
from typing import NamedTuple, Self
from uuid import uuid4

import numpy as np
import pandas as pd
from thegeodesy import u
from tqdm import tqdm

from gmeterpy.analysis import sigma_clip_mask
from gmeterpy.io._units import read_unit
from gmeterpy.io.prolet import _prolet_source
from gmeterpy.meters.freefall import (
    FreeFallDropResults,
    finite_speed_of_light_correction,
)
from gmeterpy.meters.freefall.fsol import LIGHT_SAMPLING
from gmeterpy.meters.gabl import _review, corrections, processing
from gmeterpy.meters.gabl._andrews import AndrewsSessions, fit_sessions
from gmeterpy.meters.gabl._andrews_occupation import AndrewsOccupation, combine_sessions
from gmeterpy.meters.gabl._height import HeightTransfer
from gmeterpy.meters.gabl._pressure import ATMOSPHERE, drop_order, revise_pressure
from gmeterpy.meters.gabl._provenance import write_ocean_report
from gmeterpy.meters.gabl.identity import GABLAcquisition, _observation_id
from gmeterpy.meters.gabl.parser import load_from_path
from gmeterpy.meters.gabl.revision import GABLRevision
from gmeterpy.meters.gabl.state import GABLFittedState
from gmeterpy.meters.gabl.uncertainty import GABLEstimate, UncertaintyInputs, estimate
from gmeterpy.models.ocean_loading import ocean_loading
from gmeterpy.models.polar_motion import polar_motion_correction
from gmeterpy.models.vgrad import VerticalGravityProfile
from gmeterpy.survey import Readings

GROUPS = {
    "series": ["azimuth", "seance", "series"],
    "seance": ["azimuth", "seance"],
    "azimuth": ["azimuth"],
}

_formatters = {
    "doy": "{:.0f}".format,
    "year": "{:.0f}".format,
    "time": lambda t: "-" if pd.isna(t) else f"{t:%H:%M:%S}",
    "temp": "{:.1f}".format,
    "h_eff": "{:.3f}".format,
    "v0": "{:.3f}".format,
    "xp": "{:.4f}".format,
    "yp": "{:.4f}".format,
    "drops": "{:.0f}".format,
    "series": "{:.0f}".format,
    "set": "{:.0f}".format,
    "accepted": "{:.0f}".format,
    "rejected": "{:.0f}".format,
    "date": lambda t: "-" if pd.isna(t) else f"{t:%d.%m.%Y}",
}

# The native vacuum channel counts increments of 10⁻⁵ mmHg.
_VACUUM_UNIT = read_unit({"scale": 1e-5, "powers": [["mmHg", 1]]})
_units = {
    "g": u.uGal,
    "g_result": u.uGal,
    "err": u.uGal,
    "v0": u.m / u.s,
    "z0": u.m,
    "drop_duration": u.s,
    "meter_height": u.m,
    "h_eff": u.m,
    "aero_coeff": read_unit({"scale": 1e5, "powers": [["mmHg", -1], ["uGal", 1]]}),
    "vac": _VACUUM_UNIT,
    "xp": u.arcsec,
    "yp": u.arcsec,
    "lat": u.deg,
    "lon": u.deg,
    "height": u.m,
    "pres": u.mmHg,
    "temp": u.degC,
    "baro_factor": u.uGal / u.mmHg,
    "wavelength": u.m,
}

_corrections = {
    "c_polar": (
        polar_motion_correction,
        {"xp": "xp", "yp": "yp", "lat": "lat", "lon": "lon"},
    ),
    "c_vac": (corrections._vacuum, {"x": "aero_coeff", "y": "vac"}),
    "c_atm": ATMOSPHERE,
    "c_dop": (
        finite_speed_of_light_correction,
        {"gravity": "g", "initial_velocity": "v0", "drop_duration": "drop_duration"},
    ),
}


# Preserve the original helper imports from gmeterpy.meters.gabl.core.
t_statistics = processing.t_statistics
mean_time = processing.mean_time
group_wmean = processing.group_wmean


class _ReductionSettings(NamedTuple):
    """Keep the actual grouping columns, including custom filter and mean keys."""

    sigma: float = 3.0
    reject_by: tuple[str, ...] = tuple(GROUPS["series"])
    mean_by: tuple[str, ...] = tuple(GROUPS["series"])
    mean_corrections: bool = True


def _group_columns(option, choice, previous):
    if choice is None:
        return list(previous)
    if not isinstance(choice, str) or choice not in GROUPS:
        raise ValueError(
            f"Invalid {option}: {choice!r}. Choose series, seance or azimuth."
        )
    return GROUPS[choice]


def _valid_drop_id(key):
    """Require three nonmissing fields that can serve as an inventory key."""
    return (
        isinstance(key, tuple)
        and len(key) == 3
        and pd.api.types.is_hashable(key)
        and all(pd.notna(part) for part in key)
    )


def _drop_identity(drop):
    """Keep the individual fields even if a manual record lacks a complete ID."""
    source = getattr(drop, "_gabl_source", None)
    if source is None:
        meta = drop._meta if drop._meta is not None else {}
        fields = (meta.get("seance"), meta.get("series"), meta.get("nn"))
        drop_id = fields if _valid_drop_id(fields) else None
    else:
        fields = (source.seance, source.series, source.nn)
        drop_id = fields

    return drop_id, fields


def _screen_gravity(values, sigma):
    """Exclude nonfinite drops before estimating limits from finite gravity."""
    gravity = values.to_numpy(dtype=float, na_value=np.nan)
    keep = np.isfinite(gravity)
    if keep.any():
        keep[keep] = sigma_clip_mask(gravity[keep], sigma=sigma)
    return keep


def _clear_screening(data):
    """Reinstate only drops excluded by automatic screening."""
    if "_sigma_rejected" in data:
        data["accepted"] = data.accepted | data.pop("_sigma_rejected")


def _check_station(data):
    """Check the effective station after any session metadata overrides."""
    if data.empty:
        return

    for key, label in (("station", "name"), ("sid", "identifier")):
        if key in data and data[key].nunique(dropna=False) > 1:
            raise ValueError(f"Expected one GABL station {label} for all drops")

    for key, label in (
        ("lat", "latitude"),
        ("lon", "longitude"),
        ("height", "elevation"),
    ):
        if key not in data:
            continue

        values = data[key]
        if (
            values.isna().any()
            or values.nunique() != 1
            or not np.isfinite(values.iloc[0])
        ):
            raise ValueError(f"Expected one finite GABL station {label} for all drops")


def _solid_tide(metadata):
    # Older PyGTide measurements predate the explicit effect tag.
    return metadata.get("effect") == "solid_earth_tide" or (
        metadata.get("model") == "pygtide" and "tide_system" in metadata
    )


def _is_prolet(source):
    return isinstance(source, pd.Series) and "prolet" in source.attrs


def _check_prolet_coverage(samples, epochs):
    """Require every drop to fall inside the sample interval, including its ends."""
    grid = samples.index
    if (
        not isinstance(grid, pd.DatetimeIndex)
        or not isinstance(epochs, pd.DatetimeIndex)
        or grid.empty
        or grid.hasnans
        or epochs.hasnans
        or not grid.is_unique
        or samples.hasnans
        or not np.isfinite(samples).all()
    ):
        raise ValueError("Expected finite PROLET samples and valid UTC drop times")

    if grid.tz is not None:
        grid = grid.tz_convert(None)
    if epochs.tz is not None:
        epochs = epochs.tz_convert(None)
    if grid.min() > epochs.min() or grid.max() < epochs.max():
        raise ValueError(f"PROLET {samples.name} samples must cover all UTC drop times")


def _check_tide_sources(terms, epochs, *, complete=False):
    """Allow sequential registration but require a complete replay for reduction."""
    body = ocean = None
    for name, term in terms.items():
        if term is None:
            continue
        source, _ = term
        if not _is_prolet(source):
            continue

        _check_prolet_coverage(source, epochs)
        record = _prolet_source(source)
        if record is None:
            # Editing a grid invalidates its digest, but cannot turn BODY
            # into an independent ocean correction or vice versa.
            origin = source.attrs["prolet"]
            component = origin.get("component") if isinstance(origin, dict) else None
            if component not in ("body", "body_ocean", "ocean") or name != (
                "c_ocean" if component == "ocean" else "c_tide"
            ):
                raise ValueError("Cannot register edited PROLET samples under an alias")
            if name == "c_tide" and "c_ocean" in terms:
                raise ValueError("Cannot verify ocean loading in edited PROLET samples")
            continue

        if record["component"] == "ocean":
            if name != "c_ocean":
                raise ValueError("Register PROLET Ocean as c_ocean")
            ocean = record
        else:
            if name != "c_tide":
                raise ValueError("Register PROLET BODY or Body+Ocean as c_tide")
            body = record

    if body is None:
        return

    mode = body.get("ocean_loading")
    if "c_ocean" not in terms and not (complete and mode == "replay"):
        return

    if mode == "replay":
        if ocean is None or ocean["sha256"] != body["sha256"]:
            raise ValueError(
                "PROLET replay requires the Ocean column from the same file"
            )
    elif body["component"] == "body_ocean":
        raise ValueError("PROLET Body+Ocean already includes an ocean correction")
    elif mode == "embedded":
        raise ValueError("PROLET BODY already includes ocean loading. Remove c_ocean.")
    elif mode != "separate":
        raise ValueError(
            "Unknown PROLET BODY loading. Confirm that BODY excludes ocean loading "
            "before reading it with ocean_loading='separate'."
        )


class GABLProject(Readings):
    def __init__(self, drops=None, *args, **kwargs):

        if drops is None:
            drops = []
        if "units" not in kwargs:
            kwargs["units"] = _units

        # Raw drops need the instrument models when fitted. For an existing
        # table, let Readings retain its supplied or inferred corrections.
        if not args and kwargs.get("data") is None:
            kwargs.setdefault("corrections", _corrections)

        self._drops = drops
        self._source_id = uuid4()
        self._uncertainty_sources = {}
        self._fit_count = len(drops)
        self._fit_positions = np.arange(self._fit_count)
        self._fit_gradient = 0.0
        self._fit_settings = {}
        self._set = None
        self._transfer = None
        self._pressure_revisions = {}
        self._reviews = ()
        self._reduction = _ReductionSettings()
        self._needs_filter = False
        self._path = None
        self._prolet_samples = {}

        super().__init__(*args, **kwargs)

    @classmethod
    def load(cls, path, **kwargs):
        """Read binary drops and session metadata for a GABL occupation.

        Parameters
        ----------
        path : str or path-like
            Directory containing the observation sessions. Each session
            has a ``seance.ini`` file and numbered series of binary drops.
        **kwargs
            Options for `load_from_path`. The ``timezone`` offset is instrument
            time minus UTC in hours (default zero). It is subtracted from
            each timestamp and retained for the report. The optional
            ``add_to_meta`` mapping overrides session metadata for all drops.

        Returns
        -------
        GABLProject
            Unfitted drops in UTC order. Inspect `inventory` before fitting
            or call `proc_drops` to prepare the drops for corrections.
            A directory without drops gives an empty project.

        Raises
        ------
        OSError
            If an observation file cannot be read.
        ValueError
            If a drop lacks a session, a session has no unique cardinal
            azimuth, the session or drop identifier is duplicated, or a
            binary record has an invalid sample count.
        """
        drops = load_from_path(path, **kwargs)
        offset = float(kwargs.get("timezone", 0))
        return cls(drops, meta={"instrument_minus_utc_hours": offset})

    @property
    def acquisition(self) -> GABLAcquisition:
        """Observation fingerprints in inventory order, including exclusions.

        Use ``project.acquisition.id`` to recognize a repeated recording
        and ``project.acquisition.overlap(other.acquisition)`` to check
        partial reuse. The fitted source ID separately identifies one fit.
        Table-only projects and older archives lack this evidence.
        """
        drops = [getattr(item, "model", item) for item in self._drops]
        return GABLAcquisition(
            tuple(_drop_identity(drop)[0] for drop in drops),
            tuple(_observation_id(drop) for drop in drops),
        )

    @property
    def inventory(self):
        """Trace each drop to its original binary file and session header.

        Returns
        -------
        pandas.DataFrame
            A new table with one row per trajectory, including rejected
            drops. Editing this table leaves the project unchanged.

            * ``id`` is the tuple ``(seance, series, nn)`` identifying a
              native drop within this project. The three components are
              also available as columns. Numbering may have gaps.
            * ``time`` is the timestamp from the drop metadata. `load`
              subtracts the instrument clock offset and stores UTC without
              a time zone label. For manually supplied drops, the inventory
              preserves any time zone information. Naive timestamps must
              already represent UTC.
            * ``npoints`` counts recorded crossings before any trimming.
            * ``source`` and ``header`` are the binary and session header
              paths relative to the directory passed to `load`, with
              original spelling and forward slashes.

        Notes
        -----
        Rows follow the local drop order. `load` sorts drops by UTC and
        preserves discovery order when multiple drops share an epoch.
        Match rows in `drop_results` to this table by ``id``, including
        after sorting the results or splitting a project.
        No files are reopened. Manually supplied trajectories have missing
        values for unavailable metadata. A results table alone has no
        trajectories and gives an empty inventory.

        Examples
        --------
        Inspect the sessions in ``sessions/`` before fitting, then check
        that trimming leaves the recorded crossing counts intact.

        .. code-block:: python

            from gmeterpy.meters.gabl import GABLProject

            project = GABLProject.load("sessions")
            observations = project.inventory
            print(observations[["id", "time", "source"]].head())
            project.proc_drops(before=2, progress=False)
            assert project.inventory.equals(observations)
        """
        rows = []
        for item in self._drops:
            drop = getattr(item, "model", item)
            meta = drop._meta if drop._meta is not None else {}
            drop_id, fields = _drop_identity(drop)
            source = getattr(drop, "_gabl_source", None)

            rows.append(
                (
                    drop_id,
                    meta.get("time"),
                    *fields,
                    meta.get("npoints"),
                    source.binary.as_posix() if source is not None else None,
                    source.header.as_posix() if source is not None else None,
                )
            )

        return pd.DataFrame.from_records(
            rows,
            columns=[
                "id",
                "time",
                "seance",
                "series",
                "nn",
                "npoints",
                "source",
                "header",
            ],
        )

    @property
    def drop_results(self) -> pd.DataFrame:
        """Inspect fitted and corrected gravity for every drop, including rejections.

        Returns
        -------
        pandas.DataFrame
            A detached table in current project row order, with one row per
            fitted drop. Editing the table leaves the project unchanged.

            * ``id`` is the original project-local identifier from `inventory`.
              Pass it to `fit_for` to inspect the trajectory and residuals.
            * ``time`` is the observation epoch from the current index. Native
              GABL times are UTC without a time zone label. Epochs can repeat.
            * ``seance``, ``azimuth``, ``series`` and ``nn`` are the current
              session, orientation, series and drop number.
            * ``g`` is downward-positive fitted gravity and ``err`` is its
              fit standard error, both in µGal. Each active correction has
              its own signed column in µGal. Adding these terms to ``g``
              gives ``g_result``, the corrected gravity in µGal.
            * ``accepted`` is the current inclusion flag. A correction change
              can invalidate screening. Call `filter` to screen again.
            * After `transfer`, ``h_eff`` and ``reference_height_m`` give
              source and target heights in metres. ``c_height`` is added
              to ``g_before_transfer`` in µGal. ``extrapolated`` flags
              unverified profile coverage at either end. For rejected
              rows without a valid transfer, ``c_height`` and ``g_result``
              are missing and the gravity weight remains zero.

        Raises
        ------
        RuntimeError
            If the project has no fitted trajectories.
        ValueError
            If rows cannot be matched one-to-one with fitted drops or a
            correction name conflicts with a result or review column.

        Notes
        -----
        Reading the table uses stored values only. It does not refit drops,
        evaluate corrections or run screening. A correction removed with
        ``drop=False`` remains in `data` but is absent from this table.

        Examples
        --------
        Review the fitted and corrected gravity of excluded drops in a
        directory of GABL sessions.

        .. code-block:: python

            from gmeterpy.meters.gabl import GABLProject

            project = GABLProject.load("sessions")
            project.proc_drops(progress=False)
            project.filter()
            rows = project.drop_results
            rejected = rows.loc[~rows.accepted, ["id", "time", "g", "err", "g_result"]]
            print(rejected.to_string(float_format="{:.3f}".format))
        """
        if not self._drops or not all(
            isinstance(drop, FreeFallDropResults) for drop in self._drops
        ):
            raise RuntimeError("Load GABL drops and call proc_drops() first.")

        if self._transfer is not None and self.occupation is not None:
            self._check_occupation_rows()
        return self._result_rows()

    def _result_rows(self):
        """Assemble detached drop rows from fits or a reviewed table."""
        fit_columns = ["seance", "azimuth", "series", "nn", "g", "err"]
        result_columns = ["g_result", "accepted"]
        reserved = {"id", "time", "_drop_index", "_sigma_rejected"}
        conflicts = self.corrections.keys() & reserved.union(
            fit_columns, result_columns
        )
        if conflicts:
            raise ValueError(
                f"Correction names conflict with drop results: {sorted(conflicts)}"
            )

        data = self._data
        if self._transfer is not None:
            data = self._reporting_data()
            fit_columns.extend(["h_eff", "reference_height_m", "extrapolated"])
            result_columns = ["g_before_transfer", "c_height", *result_columns]
        if not self._drops:
            fit_columns = [name for name in fit_columns if name in data]
        columns = [*fit_columns, *self.corrections, *result_columns]
        rows = data[columns].reset_index(names="time").copy()
        rows.insert(0, "id", self._drop_ids())
        return rows

    def _drop_ids(self):
        if self._drops:
            self._check_drop_indices()
            return self.inventory.id.iloc[self._data["_drop_index"]].to_numpy()
        if "nn" in self.data:
            return list(
                zip(self.data.seance, self.data.series, self.data.nn, strict=True)
            )
        return [None] * len(self.data)

    def fit_for(self, drop_id):
        """Retrieve an independent copy of a drop's stored trajectory fit.

        Parameters
        ----------
        drop_id : tuple
            Project-local ``(seance, series, nn)`` from the ``id`` column
            of `inventory`. Rejected drops remain available. After a split,
            each project can retrieve only its own drops.

        Returns
        -------
        FreeFallDropResults
            A detached copy of the fit, including the retained trajectory
            and regression diagnostics. ``results["g0"]`` is downward-positive
            gravity in µGal before corrections. ``stats_results.resid`` gives
            observed minus fitted distance in metres, one value per retained
            crossing. Editing the copy leaves the project unchanged.

        Raises
        ------
        KeyError
            If the ID is invalid or absent from this project.
        ValueError
            If more than one trajectory has this ID.
        RuntimeError
            If the requested trajectory has not been fitted.

        Notes
        -----
        Lookup uses the original drop identity even when epochs coincide
        or the results table has been reordered. It does not read files,
        repeat the fit or change screening decisions.

        Examples
        --------
        Inspect the first recorded drop in a directory of GABL sessions.

        .. code-block:: python

            from gmeterpy.meters.gabl import GABLProject

            project = GABLProject.load("sessions")
            drop_id = project.inventory.id.iloc[0]
            project.proc_drops(progress=False)
            fit = project.fit_for(drop_id)
            print(fit.results["g0"], fit.results["err"])
        """
        if not _valid_drop_id(drop_id):
            raise KeyError(drop_id)

        match = None
        for item in self._drops:
            identity, _ = _drop_identity(getattr(item, "model", item))
            if identity == drop_id:
                if match is not None:
                    raise ValueError(f"Ambiguous GABL drop ID {drop_id!r}")
                match = item

        if match is None:
            raise KeyError(drop_id)
        if not isinstance(match, FreeFallDropResults):
            raise RuntimeError(
                f"Drop {drop_id!r} has not been fitted. Call proc_drops first."
            )

        return deepcopy(match)

    def get_drops(self, azimuth=None, seance=None, series=None, accepted=True):
        data = self._drops.copy()
        if azimuth is not None:
            data = list(filter(lambda x: x._model._meta["azimuth"] == azimuth, data))
        if seance is not None:
            data = list(filter(lambda x: x._model._meta["seance"] == seance, data))
        if series is not None:
            data = list(filter(lambda x: x._model._meta["series"] == series, data))
        if accepted:
            data = list(filter(lambda x: x._model._meta["accepted"], data))
        return data

    def proc_drops(
        self, before=0, after=0, *, light_sampling=None, progress=True, **kwargs
    ):
        """Fit the trajectories and prepare one row per drop for correction.

        Parameters
        ----------
        before, after : int, optional
            Nonnegative sample counts to discard at the start and end
            of each trajectory. Both default to zero. Retain at least
            four samples per drop. Elapsed time starts at the first
            retained crossing.
        light_sampling : {"esd", "est"} or None, optional
            Sampling for the built-in light-time correction ``c_dop``.
            By default use the equal-distance approximation for OLS
            and retain the historical equal-time approximation for RLM.
            Select ``"est"`` to reproduce earlier OLS reductions.
        progress : bool, optional
            Show the fitting progress bar on standard error (default True).
        **kwargs
            Arguments for `FreeFallDrop.fit`, including the adjustment
            method (``model="OLS"`` by default) and vertical gradient.

        Returns
        -------
        None
            Replaces the raw drops with their fits. The table contains
            fitted gravity ``g`` and corrected gravity ``g_result`` in µGal.
            Use `set_correction` to select further models before filtering.

        Raises
        ------
        ValueError
            If the drops disagree on station name, identifier, latitude,
            longitude or recorded elevation, a coordinate is missing or
            nonfinite, or a session, azimuth or series is invalid.
            Also raised if the fit model, light sampling or sample counts
            are invalid.
            These checks use the values after any overrides passed to
            `load` and run before truncating any trajectory. A degenerate
            robust fit also raises this error.
        RuntimeError
            If a robust fit fails to converge. If any fit fails, all raw
            trajectories and the choice of light sampling remain available
            for a retry.

        Notes
        -----
        The observation index must represent UTC after the instrument
        clock offset has been applied. A drop retains its identity through
        grouping even when several observations have the same timestamp.
        """
        headers = pd.DataFrame.from_records(
            [drop._meta for drop in self._drops],
            columns=[
                "station",
                "sid",
                "lat",
                "lon",
                "height",
                "azimuth",
                "seance",
                "series",
                "nn",
                "time",
                "accepted",
            ],
        ).set_index("time")
        _check_station(headers)
        processing._reviewed_drops(headers, ["azimuth", "seance", "series"])

        # Drops can differ in length. Check the entire occupation before
        # replacing any raw trajectories with fits.
        model = kwargs.get("model", "OLS")
        if light_sampling is None:
            light_sampling = "esd" if model == "OLS" else "est"
        if light_sampling not in LIGHT_SAMPLING:
            raise ValueError(f"Invalid light_sampling: {light_sampling!r}")
        for drop in self._drops:
            drop._check_fit(model, before, after)

        # Truncation replaces the arrays on each drop. Fit shallow copies
        # so a later failure leaves the full occupation available for retry.
        fits = []
        data = []
        for raw in tqdm(self._drops, disable=not progress):
            drop = copy(raw).truncate(before, after)
            drop._gabl_observation_id = _observation_id(raw)
            drop._gabl_time_offset = float(raw.time[before] - raw.time[0])
            try:
                fit = drop.fit(**kwargs)
            except (ValueError, RuntimeError) as exc:
                meta = raw._meta
                raise type(exc)(
                    f"{meta['seance']}, series {meta['series']}, drop {meta['nn']}: {exc}"
                ) from exc
            fits.append(fit)
            data.append(pd.Series({**fit.results, **fit.model._meta}))

        self._drops[:] = fits
        self._source_id = uuid4()
        self._fit_gradient = kwargs.get("gradient", 0.0)
        self._fit_settings = dict(
            model=model,
            before=int(before),
            after=int(after),
            light_sampling=light_sampling,
        )
        if model == "RLM":
            norm = fits[0].stats_results.model.M
            self._fit_settings["norm"] = type(norm).__name__
            self._fit_settings["norm_parameters"] = {
                key: value
                for key, value in getattr(norm, "__dict__", {}).items()
                if isinstance(value, (int, float, str))
            }

        # Bind the schema as a constant. Readings resolves string arguments
        # as column names, and only g, v0 and duration should follow edits.
        term = self.corrections.get("c_dop")
        if (
            term
            and term[0] is finite_speed_of_light_correction
            and "schema" not in term[1]
        ):
            self.corrections["c_dop"] = (
                partial(term[0], schema=light_sampling),
                term[1],
            )

        data = pd.DataFrame(data)
        data["_drop_index"] = data.index
        data["accepted"] = data["accepted"].astype(bool)
        data["jd"] = data.set_index("time").index.to_julian_date()
        data.rename(columns={"g0": "g"}, inplace=True)
        self._data = data.sort_values("time", kind="stable").set_index("time")
        self._update_g_result()
        self.h_eff()

        self._data["time"] = self._data.index
        self._data["doy"] = self._data.index.dayofyear
        self._data["year"] = self._data.index.year
        self._data["series"] = self._data["series"].astype(int)
        self._data["nn"] = self._data["nn"].astype(int)

    def _uses_iers_poles(self):
        source, _ = self._corrections.get("c_polar", (None, {}))
        return source is corrections.polar_motion

    def _tidal_column(self, value):
        """Recognise a named copy even when pandas dropped the metadata."""
        if not isinstance(value, pd.Series) or _is_prolet(value):
            return False
        key = value.name
        if key not in self.data:
            return False
        metadata = self._column_meta.get(key) or {}
        tidal = (
            key in ("c_tide", "c_ocean")
            or "prolet" in metadata
            or _solid_tide(metadata)
            or metadata.get("effect") == "ocean_tide_loading"
        )
        return tidal and value.equals(self.data[key])

    def _bind_tide_columns(self, changed):
        """Restore the original grid when reactivating an interpolated column."""
        rebound = {}
        for name in changed & self.corrections.keys():
            source, _ = self.corrections[name]
            if self._tidal_column(source):
                source = source.name
                self._corrections[name] = (source, {})

            if not isinstance(source, str) or source not in ("c_tide", "c_ocean"):
                continue
            if source != name:
                raise ValueError(f"Register the {source} column only as {source}")
            if name in self._prolet_samples:
                rebound[name] = self.data[name]
                self._corrections[name] = (self._prolet_samples[name], {})

        return rebound

    def _recalculate(self, changed):
        rebound = self._bind_tide_columns(changed)
        _check_tide_sources(self.corrections, self.index)

        poles = {"xp", "yp"}
        if self._uses_iers_poles():
            if poles & (changed | self._corrections.keys()):
                raise ValueError("The IERS model supplies both xp and yp")

            # Retain the original pole values as columns so they follow
            # their drops through grouping, sorting and repeated epochs.
            if not self._had_iers_poles:
                for key in poles.intersection(self._data):
                    self._store_quantity("_input_" + key, self.measurement(key))
        elif self._had_iers_poles:
            for key in poles:
                saved = "_input_" + key
                self._data.pop(key)
                self._column_meta.pop(key)
                self.units.pop(key)
                if saved in self._data:
                    self._data[key] = self._data.pop(saved)
                    self._column_meta[key] = self._column_meta.pop(saved)
                    self.units[key] = self.units.pop(saved)
            changed.update(poles)

        super()._recalculate(changed)
        for name, previous in rebound.items():
            if not self.data[name].equals(previous):
                raise ValueError(f"Cannot reactivate edited PROLET column {name}")
        _check_station(self.data)

    def _update_correction(self, name):
        super()._update_correction(name)

        source, _ = self.corrections[name]
        if _is_prolet(source):
            # Retain the sample grid privately. A quantity copied out of
            # the table has only the interpolated values at drop times.
            self._prolet_samples[name] = source
            self._column_meta[name] = {"prolet": _prolet_source(source)}
            return

        # This also sees model results passed by value, through another
        # column or returned by a user-supplied callable.
        metadata = self._column_meta.get(name) or {}
        if "prolet" in metadata:
            raise ValueError("Register the PROLET series directly with set_correction")
        if _solid_tide(metadata) and name != "c_tide":
            raise ValueError("Register the solid Earth tide as c_tide")
        if metadata.get("effect") == "ocean_tide_loading" and name != "c_ocean":
            raise ValueError("Register ocean loading as c_ocean")

    def interpolate_from_ts(self, ts):
        """Interpolate signed corrections at the current GABL drop epochs.

        Parameters
        ----------
        ts : pandas.Series
            Time-indexed correction samples. PROLET times without a timezone
            are UTC and their values are in µGal, additive to downward gravity.

        Returns
        -------
        pandas.Series
            Linear interpolation in time, in the original units and drop
            order. Repeated drop epochs receive the same correction.

        Raises
        ------
        ValueError
            If PROLET samples are missing, repeated, nonfinite or do not
            bracket all drop times. Both endpoints are valid.

        Examples
        --------
        >>> import pandas as pd
        >>> from gmeterpy.meters.gabl import GABLProject
        >>> times = pd.date_range("2025-01-01", periods=2, freq="min")
        >>> samples = pd.Series([-2., -4.], index=times)
        >>> drops = pd.DataFrame({"g": [100.]}, index=[times[0] + pd.Timedelta("15s")])
        >>> GABLProject(data=drops).interpolate_from_ts(samples).item()
        -2.5
        """
        if _is_prolet(ts):
            _check_prolet_coverage(ts, self.index)
            if ts.index.tz != self.index.tz:
                if ts.index.tz is None:
                    ts = ts.tz_localize("UTC")
                ts = ts.tz_convert(self.index.tz)

        result = super().interpolate_from_ts(ts)
        if _is_prolet(ts):
            result.attrs["prolet"] = ts.attrs["prolet"].copy()
        return result

    def _inputs(self, name):
        inputs = super()._inputs(name)
        # Models reading either reported pole must run after the IERS lookup.
        if inputs & {"xp", "yp"} and self._uses_iers_poles():
            inputs.add("c_polar")
        return inputs

    def _check_ocean_inputs(self, name, kwargs):
        """Require the prepared solution to follow the current GABL drop geometry."""
        if name != "c_ocean":
            raise ValueError("Register ocean loading as c_ocean")

        # Bind recorded values by column so that edits trigger a new station
        # check and reordered drops use the correct epochs.
        bindings = dict(
            time="time", latitude="lat", longitude="lon", elevation="height"
        )
        for argument, column in bindings.items():
            if column == "time" or column in self.data:
                value = kwargs.get(argument)
                if not isinstance(value, str) or value != column:
                    raise ValueError(f"Bind {argument} to {column!r} for ocean loading")

    def _evaluate_model(self, name, source, kwargs):
        if source is corrections.solid_earth_tide and name != "c_tide":
            raise ValueError("Register the solid Earth tide as c_tide")
        if source is ocean_loading:
            raise ValueError(
                "Use corrections.ocean_loading to check GABL station geometry"
            )
        if source is corrections.ocean_loading:
            self._check_ocean_inputs(name, kwargs)
        if source is corrections.polar_motion and name != "c_polar":
            raise ValueError("Register polar motion as c_polar")

        result = super()._evaluate_model(name, source, kwargs)
        if self._tidal_column(result):
            raise ValueError("Register tidal columns directly as c_tide or c_ocean")
        if _is_prolet(result):
            raise ValueError("Register the PROLET series directly with set_correction")
        if isinstance(result, corrections.PolarMotion):
            if source is not corrections.polar_motion:
                raise ValueError(
                    "Register the polar_motion provider directly as c_polar"
                )
            self._store_quantity("xp", result.xp)
            self._store_quantity("yp", result.yp)
            return result.correction
        return result

    @contextmanager
    def _correction_edit(self):
        """Discard derived results only after a successful correction edit."""
        with super()._correction_edit() as edited:
            edited._prolet_samples = self._prolet_samples.copy()
            edited._had_iers_poles = (
                self._uses_iers_poles() and "c_polar" in self._column_meta
            )
            yield edited

            # Removing a term normally needs only a new sum. Removing the
            # IERS term also changes the input pair for any dependent models.
            if edited._had_iers_poles and "c_polar" not in edited.corrections:
                edited._recalculate({"xp", "yp"})

            screened = "_sigma_rejected" in self._data
            rescreen = screened and not self._data.g_result.equals(
                edited._data.g_result
            )
            if rescreen:
                if self._reviews:
                    edited._data["accepted"] = _review.initial_flags(
                        self.data, _review.positions(self._drop_ids()), self._reviews
                    )
                _clear_screening(edited._data)

            # A replaced model or reading has its own unassessed error.
            # Keeping the column name alone does not imply a common source.
            replaced = {
                (name, True)
                for name, term in edited.corrections.items()
                if term is not self.corrections.get(name)
                or name not in self._data
                or name not in edited._data
                or not self._data[name].equals(edited._data[name])
            }
            readings = {"pres": "barometer", "baro_factor": "baro_factor"}
            changed = {
                key
                for key in readings
                if key in edited._data
                and (
                    key not in self._data
                    # Staging shares untouched records. Replacing an input
                    # creates a fresh record even for identical readings.
                    or self._column_meta.get(key) is not edited._column_meta.get(key)
                    or self.units.get(key) != edited.units.get(key)
                    or not self._data[key].equals(edited._data[key])
                )
            }

        for key in changed:
            self._pressure_revisions.pop(key, None)
            replaced.add((readings[key], False))
        for source in replaced:
            self._uncertainty_sources[source] = uuid4()

        # Keep the grid while its column survives, including drop=False.
        self._prolet_samples = {
            name: series
            for name, series in edited._prolet_samples.items()
            if "prolet" in (self._column_meta.get(name) or {})
        }
        self._set = None
        if rescreen:
            self._needs_filter = True
            self._sync_acceptance()

    def _check_drop_indices(self):
        """Require one reviewed row per fit, even when epochs repeat."""
        if not self._drops:
            return

        indices = self._data.get("_drop_index")
        expected = pd.RangeIndex(len(self._drops))
        if (
            indices is None
            or not pd.api.types.is_integer_dtype(indices)
            or not expected.equals(pd.Index(indices).sort_values())
        ):
            raise ValueError(
                "Expected one GABL row per fitted drop. Mark exclusions with accepted=False."
            )

    def split(self, *args, **kwargs):
        """Split a reviewed GABL project into independently reducible groups.

        Parameters
        ----------
        *args, **kwargs
            Arguments to pandas.DataFrame.groupby, for example "seance"
            to review sessions separately. Missing keys are retained as
            groups by default to keep every drop available for review.

        Returns
        -------
        list of GABLProject
            Each project holds its own rows, matching fits and correction
            settings. Existing acceptance decisions are retained. Calculate
            new means for each group before reporting it.

        Raises
        ------
        ValueError
            If fitted drops cannot be matched one-to-one with table rows.
        """
        self._check_drop_indices()
        kwargs.setdefault("dropna", False)
        projects = super().split(*args, **kwargs)
        for project in projects:
            project._set = None
            if project._drops:
                indices = project.data["_drop_index"]
                project._fit_positions = self._fit_positions[indices.to_numpy()]
                project._drops = [project._drops[i] for i in indices]
                project._data = project.data.assign(_drop_index=np.arange(len(indices)))
            if self._reviews:
                keys = set(project._drop_ids())
                project._reviews = tuple(
                    edit for edit in self._reviews if edit.key in keys
                )

        return projects

    def _sync_acceptance(self):
        if self._drops:
            for index, accepted in zip(
                self._data["_drop_index"], self._data.accepted, strict=True
            ):
                self._drops[index]._model._meta["accepted"] = bool(accepted)

    def filter(self, by=None, sigma=3.0):
        """Screen corrected gravity within each group of drops.

        Parameters
        ----------
        by : str or list of str, optional
            Grouping columns. The default screens each series separately
            within its azimuth and session.
        sigma : float, optional
            Symmetric clipping limit in population standard deviations.
            Must be positive and finite. The default is 3.0. Values on
            the limits are retained.

        Returns
        -------
        GABLProject
            This project, with acceptance flags updated in the table and
            fitted drops. Rows are sorted by time. Previous means expire.

        Raises
        ------
        ValueError
            If the limit, session identity, grouping keys, timestamps or
            acceptance flags are invalid.

        Notes
        -----
        Nonfinite corrected gravity is rejected before clipping. Previously
        excluded finite drops contribute to the limits and remain excluded.
        Changing corrected gravity clears only exclusions made
        by this filter. Use `reprocess` to repeat the screening and update
        the full occupation with the last grouping and limit.
        """
        if by is None:
            by = GROUPS["series"]
        self._screen(by, sigma, reset=False)
        self._sync_acceptance()
        return self

    def _screen(self, by, sigma, *, reset):
        """Screen a copy of the table, leaving the trajectory flags untouched."""
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("GABL sigma must be finite and positive")

        self._check_drop_indices()
        by = [by] if isinstance(by, str) else list(by)
        data = processing._reviewed_drops(self._data, by)
        if self._reviews:
            positions = _review.positions(self._drop_ids())
            if not self._needs_filter:
                data["accepted"] = _review.initial_flags(data, positions, self._reviews)
        if reset:
            _clear_screening(data)

        groups = data.groupby(by, observed=True)
        within_limits = groups.g_result.transform(_screen_gravity, sigma=sigma)
        newly_rejected = data.accepted & ~within_limits
        data["_sigma_rejected"] = data.get("_sigma_rejected", False) | newly_rejected
        data["accepted"] = data.accepted & within_limits
        if self._reviews:
            _review.apply(data, positions, self._reviews)

        self._data = data.sort_index(kind="stable")
        self._reduction = self._reduction._replace(sigma=sigma, reject_by=tuple(by))
        self._needs_filter = False
        self._set = None

    def _reporting_data(self):
        """Express pole coordinates in arcseconds and pressure in mmHg."""
        # A reviewed drop table can also be supplied without a trajectory fit.
        self._check_drop_indices()
        reading = self._pressure_revisions.get("pres")
        if reading is not None and reading.alignment is not None:
            reading.aligned(self, "pres", self._drop_ids())
        _check_station(self.data)
        _check_tide_sources(self.corrections, self.index, complete=True)
        data = self._data.copy(deep=False)
        for key in ("xp", "yp", "pres"):
            unit = _units[key]
            if self.units.get(key, unit) != unit:
                data[key] = self.quantity(key).m_as(unit)
        if self._transfer is not None:
            data = self._transfer.apply(self, data)
        return data

    def _gravity_terms(self):
        """Signed corrections in the order applied to fitted gravity."""
        terms = list(self.corrections)
        if self._transfer is not None:
            terms.append("c_height")
        return terms

    def _drop_decisions(self):
        """Retain the drop identities, grouping and gravity terms used in the mean."""
        keys = [
            "_drop_index",
            "seance",
            "azimuth",
            "series",
            "nn",
            *self._set._data.index.names,
            "station",
            "height_datum",
            "h_eff",
            "meter_height",
            "v0",
            "drop_duration",
            "baro_factor",
            "pres",
            "height",
            "vac",
            "aero_coeff",
            "g",
            "err",
            *self.corrections,
            "g_result",
            "accepted",
            "_sigma_rejected",
        ]
        rows = self._data[[key for key in dict.fromkeys(keys) if key in self._data]]
        if self._transfer is not None:
            rows = rows.assign(h_eff=self._transfer.heights(self))
        return rows

    def _check_occupation_rows(self):
        """Allow a row permutation while guarding against stale occupation weights."""
        current = self._drop_decisions()
        saved = self._set._decisions
        if current.equals(saved):
            return

        identity = ["_drop_index"] if self._drops else ["seance", "series", "nn"]
        if set(identity) <= set(current) & set(saved):
            if current.sort_values(identity).equals(saved.sort_values(identity)):
                return
        raise ValueError("GABL drop data changed. Recalculate the occupation first.")

    def mean(self, by=None, corrections=True):
        """Summarise accepted drops using their current corrected gravity.

        Parameters
        ----------
        by : list of str, optional
            Grouping columns. The default forms one mean per session,
            azimuth and series.
        corrections : bool, optional
            Include the means of individual correction columns in the
            output by default. This does not change the gravity being averaged.

        Returns
        -------
        GABLProject
            This project with a new set of means and standard errors in µGal.
            Fully rejected groups retain their counts and have no estimate.
            A singleton has no sample error and cannot enter an occupation
            estimate. Check the rejection flags or select a coarser grouping.

        Raises
        ------
        RuntimeError
            If corrections changed the gravity used for the last screening.
            Call `filter` again before computing means.
        ValueError
            If a fitted drop is missing, a group identifier is invalid,
            accepted gravity is nonfinite, station fields are inconsistent,
            a supplied station coordinate is nonfinite, PROLET samples
            do not cover the drops or a replay lacks the matching Ocean column.
        """
        if self._needs_filter:
            raise RuntimeError("Corrected gravity changed. Run filter() again first.")

        corrs = self._gravity_terms() if corrections else ()
        self._set = GABLSet(
            processing.aggregate_drops(self._reporting_data(), by, corrs),
            transfer=self._transfer,
        )
        self._set._decisions = self._drop_decisions().copy()
        self._reduction = self._reduction._replace(
            mean_by=tuple(self._set._data.index.names), mean_corrections=corrections
        )
        return self

    def reprocess(
        self,
        *,
        sigma: float | None = None,
        reject_by: str | None = None,
        mean_by: str | None = None,
    ) -> Self:
        """Screen the current corrected drops and recompute occupation gravity.

        Use this after revising a correction or to try another screening
        limit or grouping. The final downward gravity and its standard error
        are in ``occupation.final`` in µGal. Use `copy` first to keep both
        solutions for comparison.

        Parameters
        ----------
        sigma : float or None, optional
            Positive finite clipping limit in population standard deviations.
            None reuses the last successful limit, initially 3.0.
        reject_by, mean_by : {"series", "seance", "azimuth"} or None, optional
            Independent groups for screening and averaging. Group by series
            within each session and azimuth, by session within each azimuth,
            or by azimuth alone. None reuses the corresponding last successful
            grouping, initially "series". Explicit `filter` and `mean` calls
            also set these defaults.

        Returns
        -------
        GABLProject
            This project with time-ordered drops, updated acceptance flags,
            `group_means` and `occupation`. Inspect `drop_contributions` and
            `correction_summary` to trace the result. Call `report` to write
            the occupation tables. A failed reduction leaves the project
            as it was at entry.

        Raises
        ------
        RuntimeError
            If the project has no drop table yet. Fit raw drops with
            `proc_drops` first.
        ValueError
            If a setting, drop identity, station or tide source is invalid,
            no drops survive or a contributing group has fewer than two
            accepted drops or lacks a positive finite standard error.

        Notes
        -----
        `add_quantity_column` and `set_correction` update the affected
        corrections. After editing model inputs directly, call
        `refresh_corrections` first. This method reads stored ``g_result``
        values at the UTC drop epochs without refitting trajectories,
        evaluating models or writing files. Summaries and reports express
        pressure in mmHg, preserving the input unit in the drop table.
        On a transferred project, screening uses gravity at the original
        effective heights. The saved profile is applied before averaging.

        Automatic rejections are reconsidered. Drops excluded before
        screening stay excluded. Setting ``accepted=False`` again on an
        automatically rejected drop records no separate manual decision.
        Explicit decisions made with `revise_screening` are replayed by ID.
        A conflict with the new screening stops the reduction.
        As in `filter`, all finite values contribute to the clipping limits.
        The last `mean` choice to include or omit individual correction
        columns is retained. See `~gmeterpy.meters.gabl.process_occupation`
        for the weighting of groups and opposing azimuths.

        Examples
        --------
        Apply a signed offset to a copy of a synthetic drop table.

        >>> import pandas as pd
        >>> from gmeterpy.meters.gabl import GABLProject
        >>> drops = pd.DataFrame(
        ...     dict(seance="north", azimuth="n", series=1, doy=1, year=2025,
        ...          nn=[1, 2], g=[980000001., 980000003.], err=1.,
        ...          accepted=True, xp=0., yp=0.,
        ...          pres=750., temp=20., h_eff=0.8, v0=0.45),
        ...     index=pd.date_range("2025-01-01", periods=2, freq="10s"),
        ... )
        >>> original = GABLProject(data=drops).reprocess()
        >>> revised = original.copy()
        >>> revised.set_correction("c_bias", -2.0)
        >>> revised.reprocess().occupation.final.g_result.item()
        980000000.0
        >>> original.occupation.final.g_result.item()
        980000002.0
        >>> revised.drop_contributions.weight.tolist()
        [0.5, 0.5]
        >>> revised.drop_contributions.contribution.sum().item()
        980000000.0
        >>> revised.correction_summary.to_dict()
        {'g': 980000002.0, 'c_bias': -2.0}
        """
        if self._data.empty or not all(
            isinstance(drop, FreeFallDropResults) for drop in self._drops
        ):
            raise RuntimeError("Fit raw GABL drops with proc_drops() first.")

        settings = self._reduction
        if sigma is None:
            sigma = settings.sigma
        screening = _group_columns("reject_by", reject_by, settings.reject_by)
        averaging = _group_columns("mean_by", mean_by, settings.mean_by)

        # The staged project shares the fitted trajectories. Defer updating
        # their flags until the occupation estimate succeeds.
        staged = copy(self)
        staged._screen(screening, sigma, reset=True)
        staged.mean(by=averaging, corrections=settings.mean_corrections)
        staged._set.proc()

        self._data = staged._data
        self._set = staged._set
        self._reduction = staged._reduction
        self._needs_filter = False
        self._sync_acceptance()
        return self

    def andrews_sessions(self) -> AndrewsSessions:
        """Fit Andrews' wave to corrected downward gravity in each session.

        Returns
        -------
        AndrewsSessions
            Detached session statistics in µGal and per-drop weights.
            The project, its acceptance flags and occupation are unchanged.

        Raises
        ------
        ValueError
            For invalid sessions, incomplete corrections or a height
            transfer, or if any session lacks two finite eligible drops,
            positive residual scale or a stable converged fit.

        Notes
        -----
        Use original effective heights and one independent, equally precise
        sample of drops per session. The fit pools series within a session
        and reconsiders automatic sigma exclusions. Prior exclusions and
        explicit review decisions are respected. Reinstatement makes a
        drop eligible but cannot guarantee positive weight.

        The location and H1 sampling error follow
        `thegeodesy.analysis.andrews_location`. The error excludes systematic
        sources and time correlation. No occupation estimate is formed.

        Examples
        --------
        >>> import pandas as pd
        >>> from gmeterpy.meters.gabl import GABLProject
        >>> data = pd.DataFrame(
        ...     dict(seance="north", azimuth="n", series=1, nn=[1, 2, 3],
        ...          g=[981000000., 981000001., 981000002.], accepted=True),
        ...     index=pd.date_range("2025-01-01", periods=3, freq="10s"),
        ... )
        >>> result = GABLProject(data=data).andrews_sessions()
        >>> result.summary.g_result.item()
        981000001.0
        """
        return fit_sessions(self)

    def andrews_occupation(self, inputs=None) -> AndrewsOccupation:
        """Combine robust session estimates into one balanced occupation.

        Parameters
        ----------
        inputs : UncertaintyInputs, optional
            Calibration and model errors for fitted drops, as in `estimate`.
            Missing sources remain unknown. For a table without trajectory
            fits, omit this argument. Only sampling precision is then available.

        Returns
        -------
        AndrewsOccupation
            Detached results for downward gravity in µGal. Without a
            `transfer` these refer to the original effective heights,
            which can differ between drops. A prior transfer applies to
            each drop before the robust fit.

        Raises
        ------
        ValueError
            For unpaired azimuths, invalid session fits, a non-unique
            linearisation or inconsistent calibration or height inputs.
        TypeError
            If inputs are not an UncertaintyInputs instance.

        Notes
        -----
        Fit as in `andrews_sessions`. Assume independent session sampling
        errors. Weight repeat sessions by inverse squared H1 error within
        each azimuth. Average the two sides of each opposing pair equally,
        then give each complete pair equal weight. This cancels additive
        effects that reverse sign across a pair. The statistical error
        excludes drift and excess scatter between sessions.

        Propagate physical sources at fixed session combination weights
        through the local Andrews fit including its residual scale.
        The two uncertainty estimates can overlap through drop noise.
        Do not add them in quadrature.

        Examples
        --------
        >>> import pandas as pd
        >>> rows = pd.DataFrame(
        ...     dict(seance=["A"] * 3 + ["B"] * 3, azimuth=list("nnnsss"),
        ...          series=1, nn=[1, 2, 3] * 2, accepted=True,
        ...          g=[99., 100., 101., 103., 104., 105.]),
        ...     index=pd.date_range("2025-01-01", periods=6, freq="10s"),
        ... )
        >>> result = GABLProject(data=rows).andrews_occupation()
        >>> float(result.gravity.nominal.m_as(u.uGal))
        102.0
        """
        return combine_sessions(self, inputs)

    @property
    def drop_review(self) -> pd.DataFrame:
        """Return a detached table of screening and operator decisions.

        Each row has the original drop ID, UTC time, final acceptance and
        dimensionless gravity weight. ``initial_accepted`` and ``initial_reason``
        describe the selection before operator review (accepted, prior
        exclusion, sigma or nonfinite). ``reason`` gives the current status.
        Reversing a decision restores the original classification.
        ``explanation`` retains the latest operator reason, empty if untouched.
        A completed occupation and unique IDs are required.
        """
        return _review.review_table(self)

    def revise_screening(self, *, reject=(), reinstate=(), reason: str) -> Self:
        """Reject or reinstate named drops on a copy of a completed occupation.

        Parameters
        ----------
        reject, reinstate : tuple or iterable of tuple, optional
            Original ``(seance, series, nn)`` IDs from `drop_review`. Each
            defaults to no changes. A drop can appear only once in a call
            and its acceptance must change.
        reason : str
            Nonblank explanation for this review.

        Returns
        -------
        GABLProject
            Independent result with revised flags, group means, weights and
            downward gravity in µGal. Call `estimate` to propagate uncertainty
            with the new selection. The original remains unchanged.

        Raises
        ------
        RuntimeError
            If the occupation has not been processed.
        ValueError
            For stale data, missing or invalid IDs, redundant decisions,
            nonfinite reinstatements, or a selection that cannot be reduced.

        Notes
        -----
        Review follows screening at the original effective heights. No
        trajectory fit or clipping limit is recalculated here. A later
        `reprocess` repeats screening and applies the decisions in order.
        If a decision becomes redundant, start from the earlier review
        and reconsider the edit under the new settings.

        Examples
        --------
        For a completed project, exclude a drop after inspecting its fit.

        .. code-block:: python

            rows = project.drop_review
            key = rows.loc[rows.accepted, "id"].iloc[0]
            trial = project.revise_screening(reject=key, reason="Vibration in residuals")
            restored = trial.revise_screening(reinstate=key, reason="Check sensitivity")
        """
        if self.occupation is None:
            raise RuntimeError("Process the GABL occupation before reviewing drops")
        self._check_occupation_rows()
        changes = _review.decisions(reject, reinstate, reason)
        index = _review.positions(self._drop_ids())

        result = self.copy()
        _review.apply(result.data, index, changes)
        result._reviews += changes
        settings = result._reduction
        result.mean(by=settings.mean_by, corrections=settings.mean_corrections)
        result._set.proc()
        result._sync_acceptance()
        return result

    @property
    def pressure_series(self):
        """Original external PressureSeries, or None for per-drop inputs."""
        reading = self._pressure_revisions.get("pres")
        if reading is None or reading.alignment is None:
            return None
        return deepcopy(reading.alignment.series)

    @property
    def pressure_alignment(self) -> pd.DataFrame | None:
        """Trace external pressure samples and weights in current drop order.

        Returns
        -------
        pandas.DataFrame or None
            One row per drop ID including exclusions, or None for per-drop
            inputs. Left and right IDs index `pressure_series`. An exact
            match uses the same sample twice with weights one and zero.
            ``gap_s`` and ``max_gap_s`` give elapsed seconds.
        """
        reading = self._pressure_revisions.get("pres")
        if reading is None or reading.alignment is None:
            return None
        ids = self._drop_ids()
        reading.aligned(self, "pres", ids)
        order = drop_order(reading.ids, ids, subset=True)
        return reading.alignment.table(ids, order)

    def revise_pressure(
        self, pressure=None, *, baro_factor=None, drop_ids=None, max_gap=None
    ) -> Self:
        """Reprocess a copy with revised pressure readings or barometer calibration.

        Parameters
        ----------
        pressure : pint.Quantity, thegeodesy.metrology.Quantity, Measurement or PressureSeries, optional
            Positive absolute pressure, for example in hPa or mmHg. Give
            the replacement values including any offset. Omit to retain
            the current readings and their sources. Use a
            ``gmeterpy.models.Measurement`` to record instrument metadata.
        baro_factor : pint.Quantity, thegeodesy.metrology.Quantity or Measurement, optional
            Signed coefficient in acceleration per pressure. The built-in
            correction adds this factor times measured minus normal pressure
            to downward gravity. Omit to keep the current factor.
        drop_ids : sequence of tuple, optional
            IDs for vector inputs, one per drop including exclusions.
            By default vectors follow the current `drop_results` order.
            Each ID is ``(seance, series, nn)``. Scalars apply to all drops.
            Omit for a PressureSeries, which uses the UTC epochs instead.
        max_gap : pint.Quantity, optional
            Required only for a PressureSeries. Positive upper bound on
            the elapsed interval between bracketing samples. All drops,
            including exclusions, must be covered. See `pressure_alignment`.

        Returns
        -------
        GABLProject
            Independent copy with the same trajectory fits, manual exclusions,
            screening settings, averaging groups and optional height transfer.
            The original project is unchanged.

        Raises
        ------
        RuntimeError
            If the fitted occupation is unavailable.
        TypeError
            If a value has no physical units.
        ValueError
            If neither input is given, a unit, value or ID is invalid,
            the built-in atmospheric correction is inactive or the new
            occupation cannot be reduced.

        Notes
        -----
        Unknown errors in the original inputs are replaced along with their
        values. Ordinary Pint replacements are exact. Use `thegeodesy.metrology.Quantity`
        to retain uncertainty, including an unassessed error. Include each
        revised input's uncertainty here and omit its corresponding
        `UncertaintyInputs` field when calling `estimate`. Reuse a source to
        describe the same calibration in two solutions.

        Examples
        --------
        Apply a common calibration increment to all readings and keep the
        original errors, even when observation times coincide.

        .. code-block:: python

            from thegeodesy import u
            from thegeodesy.metrology import Quantity
            from gmeterpy.meters.gabl import process_project

            project = process_project("sessions", tide="tide.dat", prolet_ocean="embedded")
            before = project.estimate()
            offset = Quantity(0 * u.hPa, uncertainty=0.2, name="calibration")
            revised = project.revise_pressure(
                before.pressure + offset, drop_ids=before.input_ids
            )
            change = revised.estimate().compare(before)
            print(change.gravity.nominal, change.uncertainty_budget.table())
        """
        return revise_pressure(self, pressure, baro_factor, drop_ids, max_gap)

    def transfer(
        self,
        *,
        height: u.Quantity,
        profile: VerticalGravityProfile | None = None,
        height_datum: str | None = None,
        allow_extrapolation: bool = False,
    ) -> Self:
        """Reduce a copy of the reviewed occupation to one reference height.

        Parameters
        ----------
        height : pint.Quantity
            Finite scalar length above the local datum, positive upwards.
        profile : VerticalGravityProfile, optional
            Independent vertical survey of the same station. Required on
            the first transfer. Omit to reuse the previous profile.
        height_datum : str, optional
            Origin of the measured setup heights. Must match the profile.
            Defaults to the prior transfer datum or ``meta["height_datum"]``.
            Supply it explicitly if neither is available.
        allow_extrapolation : bool, optional
            By default the observed interval must cover the target and
            every accepted effective height. True permits unknown or
            insufficient coverage and flags affected rows in `drop_contributions`.

        Returns
        -------
        GABLProject
            An independent project with recomputed group means, standard
            errors, weights and occupation gravity at `reference_height`.
            The original project and its fits are unchanged.

        Raises
        ------
        RuntimeError
            If the occupation has not been processed.
        TypeError
            If the profile, scalar length or extrapolation option is invalid.
        ValueError
            If station, datum, units or coverage are inconsistent, values
            are nonfinite, rows changed or the new means cannot be combined.

        Notes
        -----
        The input table `data` retains gravity at the original effective
        heights. For each reviewed drop, add ``p(height) - p(h_eff)`` in
        µGal to downward-positive gravity before averaging. A new transfer
        always starts from these original rows. `reprocess` repeats screening
        there before applying the transfer once. Station elevation and the
        ellipsoidal height used by tide models are unaffected. The reported
        standard error describes scatter and excludes profile uncertainty.

        Examples
        --------
        >>> import pandas as pd
        >>> from thegeodesy import u
        >>> from gmeterpy.meters.gabl import GABLProject
        >>> from gmeterpy.models import VerticalGravityProfile
        >>> drops = pd.DataFrame(
        ...     dict(station="A", seance="N", azimuth="n", series=1, nn=[1, 2],
        ...          doy=1, year=2025, g=[980000001., 980000003.], accepted=True,
        ...          xp=0., yp=0., pres=750., temp=20., h_eff=0.5, v0=0.45),
        ...     index=pd.date_range("2025-01-01", periods=2, freq="10s"),
        ... )
        >>> original = GABLProject(data=drops).reprocess()
        >>> profile = VerticalGravityProfile(
        ...     [0, -300], station="A", height_datum="mark", height_range=(0, 1))
        >>> result = original.transfer(height=100*u.cm, profile=profile, height_datum="mark")
        >>> result.correction_summary.to_dict()
        {'g': 980000002.0, 'c_height': -150.0}
        >>> bool(result.transfer(height=50*u.cm).gravity == original.gravity)
        True
        """
        if self.occupation is None:
            raise RuntimeError("Process the occupation before transferring gravity.")
        self._check_occupation_rows()
        transfer = HeightTransfer.bind(
            self, height, profile, height_datum, allow_extrapolation
        )
        result = self.copy()
        result._transfer = transfer
        settings = result._reduction
        result.mean(by=settings.mean_by, corrections=settings.mean_corrections)
        result._set.proc()
        return result

    @property
    def reference_height(self) -> u.Quantity | None:
        """Target height in metres above the local datum, or None before transfer."""
        return None if self._transfer is None else self._transfer.target_m * u.m

    @property
    def height_profile(self) -> VerticalGravityProfile | None:
        """Profile used for the current transfer, or None at the original heights."""
        return None if self._transfer is None else self._transfer.profile

    @property
    def gravity(self) -> u.Quantity | None:
        """Downward occupation gravity in µGal, or None before processing."""
        if self.occupation is None:
            return None
        self._check_occupation_rows()
        return self.occupation.final.g_result.item() * u.uGal

    def fitted_state(self) -> GABLFittedState:
        """Collect the stored fits and numerical evidence for an occupation.

        Returns
        -------
        GABLFittedState
            A detached record of the retained trajectories, fit covariance,
            UTC observations, correction sources and reduction tables.
            Gravity and signed corrections are positive downwards in µGal.
            Capturing does not refit, evaluate models or reopen input files.
            Use `snapshot` for uncertainty inputs and reduction history.

        Raises
        ------
        RuntimeError
            If the occupation or individual trajectory fits are missing.
        ValueError
            If the reviewed observations no longer match the fits or results.

        Examples
        --------
        Inspect a retained fit after calling `process_project`.

        .. code-block:: python

            state = project.fitted_state()
            fit = state.fit_for(state.inventory.id.iloc[0])
            print(fit.results["g0"], fit.covariance[1, 1])
        """
        return GABLFittedState._capture(self)

    def snapshot(
        self,
        inputs: UncertaintyInputs | None = None,
        *,
        reason: str = "Initial reduction",
    ) -> GABLRevision:
        """Capture an independent in-memory reduction for further review.

        Parameters
        ----------
        inputs : UncertaintyInputs or None, optional
            Error sources for `estimate`. By default capture the conditional
            budget with unassessed sources for zero-gradient fits. For a
            table without fits or a nonzero-gradient fit, omit this argument
            to capture a nominal reduction only.
        reason : str, optional
            Nonblank explanation recorded on the root, by default
            "Initial reduction".

        Returns
        -------
        GABLRevision
            Snapshot with a unique ID, drop decisions, weights, downwards
            gravity in µGal and, where supported, the propagated budget.
            Its child revisions share the original fit identities.

        Raises
        ------
        RuntimeError
            If the occupation is incomplete or the requested budget needs fits.
        ValueError
            If the reason, drop identities or uncertainty inputs are invalid.

        Examples
        --------
        With a completed project, compare two reductions of the same fits.

        .. code-block:: python

            base = project.snapshot()
            trial = base.reprocess(sigma=4, reason="Check sensitivity to clipping")
            print(trial.history, trial.estimate().compare(base.estimate()).gravity.nominal)
        """
        return GABLRevision._capture(self.copy(), inputs, "initial", reason)

    def estimate(self, inputs: UncertaintyInputs | None = None) -> GABLEstimate:
        """Propagate shared inputs through a fitted GABL occupation.

        Parameters
        ----------
        inputs : UncertaintyInputs or None, optional
            Uncertainty assumptions for the current corrected observations.
            With None the known component comes from the joint trajectory
            fit covariance. Missing calibrations and correction uncertainties
            remain visible. No instrument specifications are inferred.

        Returns
        -------
        GABLEstimate
            Original downward gravity, conditional budget, statistical
            standard error, accepted drops and contributing groups in µGal.
            The result is independent of later changes to the project.

        Raises
        ------
        RuntimeError
            If fitted trajectories or a completed occupation are missing.
        TypeError
            If inputs are not an UncertaintyInputs instance.
        ValueError
            If a fit has a nonzero gradient, the reviewed data changed,
            a physical input is inconsistent or a source cannot be assigned.

        Notes
        -----
        The first-order calculation conditions on the selected drops,
        observed weights, station geometry and UTC epochs. It treats the
        individual trajectory fits as independent given shared calibrations.
        It propagates fitted gravity and velocity together through the
        selected light-time model. For transferred solutions all fitted
        trajectories enter the series geometry, including rejected drops.
        Use an independent survey for the vertical profile. The method
        does not estimate selection, weight or extrapolation uncertainty.
        The original scatter-based error is reported separately.

        Examples
        --------
        Inspect the known contribution and unresolved inputs for a project
        processed with a PROLET body tide that includes ocean loading.

        .. code-block:: python

            from gmeterpy.meters.gabl import process_project

            project = process_project("sessions", tide="tide.dat", prolet_ocean="embedded")
            result = project.estimate()
            print(result.gravity.nominal, result.statistical_error)
            print(result.uncertainty_budget.table())
            print(result.uncertainty_budget.missing)
        """
        return estimate(self, inputs)

    @property
    def group_means(self):
        """Group estimates and accepted and rejected counts from the last mean.

        Returns
        -------
        pandas.DataFrame or None
            One row per group, including fully rejected groups. Gravity and
            its standard error are in µGal. Pressure is in mmHg. Returns
            None before averaging or after a correction change or a new
            screening. Treat the returned table as read-only.
        """
        return None if self._set is None else self._set._data

    @property
    def occupation(self):
        """Return the occupation estimates at the precision used in the reduction.

        Returns
        -------
        OccupationResult or None
            Session (when available), azimuth, direction and final estimates
            in µGal, with the direction comparison when both contribute.
            Returns None until the current group means have been processed.
            The tables are shared with the reports. Treat them as read-only.
        """
        groups = self._set
        if groups is None or groups._final is None:
            return None

        return processing.OccupationResult(
            groups._seances,
            groups._azimuths,
            groups._directions,
            groups._t_test,
            groups._final,
        )

    @property
    def drop_contributions(self) -> pd.DataFrame | None:
        """Trace each drop's share of the current occupation gravity.

        Returns
        -------
        pandas.DataFrame or None
            A detached copy of `drop_results` with two additional columns.
            The dimensionless ``weight`` values sum to one. Each
            ``contribution`` is the weight times downward-positive
            ``g_result`` in µGal. Both are zero for rejected drops, even
            when their gravity is nonfinite. The contributions sum to
            ``occupation.final.g_result`` up to rounding.

            A reviewed table without fits must supply gravity in µGal.
            Unavailable fit columns are omitted. The ID is the supplied
            ``(seance, series, nn)`` or missing if no drop numbers were
            supplied. Returns None until the current occupation is processed.

        Raises
        ------
        ValueError
            If drop data changed since averaging, rows cannot be matched
            to fits or a correction name conflicts with an output column.

        Notes
        -----
        Accepted drops share their group weight equally. Within each
        azimuth, groups across all sessions receive weights proportional
        to the inverse squared standard error of their mean. Each available
        direction has equal weight, shared equally by its contributing
        azimuths. The Welch comparison affects only the reported error.

        These coefficients describe the current solution. `reprocess` can
        change both the accepted drops and the group standard errors.
        See `correction_summary` for the signed gravity terms.

        Examples
        --------
        Inspect the largest weights after reducing a directory of sessions.

        .. code-block:: python

            from gmeterpy.meters.gabl import GABLProject

            project = GABLProject.load("sessions")
            project.proc_drops(progress=False)
            rows = project.reprocess().drop_contributions
            print(rows.nlargest(5, "weight")[["id", "weight", "contribution"]])
        """
        occupation = self.occupation
        if occupation is None:
            return None

        self._check_occupation_rows()
        conflicts = self.corrections.keys() & {"weight", "contribution"}
        if conflicts:
            raise ValueError(
                f"Correction names conflict with drop contributions: {sorted(conflicts)}"
            )

        rows = self._result_rows()
        rows["weight"] = processing._drop_weights(
            self._reporting_data(), self.group_means, occupation.directions
        )
        gravity = rows.g_result.where(rows.accepted.astype(bool), 0.0)
        rows["contribution"] = rows.weight * gravity
        return rows

    @property
    def correction_summary(self) -> pd.Series | None:
        """Decompose the current occupation gravity into signed terms in µGal.

        Returns
        -------
        pandas.Series or None
            A detached series of weighted sums, starting with uncorrected
            downward gravity (``g``) followed by each active signed
            correction in application order. Positive terms increase
            gravity. The sum gives the final occupation gravity up to
            rounding. Returns None until the current occupation is available.

        Raises
        ------
        ValueError
            If `drop_contributions` cannot be assembled or the accepted
            drops lack a consistent decomposition of corrected gravity.

        Notes
        -----
        Uses the stored terms and `drop_contributions` weights, even if
        `mean` omitted correction columns. No model is evaluated again.
        Changing a correction can also change the weights and rejection
        decisions. Use `reprocess` to measure that change. Uncertainty
        propagation requires a separate analysis.
        """
        rows = self.drop_contributions
        if rows is None:
            return None
        if "g" not in rows:
            raise ValueError(
                "Uncorrected gravity 'g' is required for a correction summary."
            )

        accepted = rows.loc[rows.accepted.astype(bool)]
        total = accepted.g
        for name in self._gravity_terms():
            total = total + accepted[name]
        if not np.array_equal(total, accepted.g_result):
            raise ValueError("GABL gravity and corrections do not sum to g_result.")

        terms = accepted[["g", *self._gravity_terms()]]
        weighted = terms.mul(accepted.weight, axis="index")
        return weighted.sum(skipna=False).rename("contribution_uGal")

    def get_residuals(self, by=None):
        if by is None:
            by = ["azimuth", "seance", "series"]
        out = []
        for idx, _group in self._data.groupby(by):
            drops = self.get_drops(*idx)
            residuals = []
            for drop in drops:
                residuals.append(drop.stats_results.resid.tolist())
            out.append((idx, residuals))
        return out

    def plot_residuals(self, by=None):
        """Plot the mean trajectory residuals of accepted drops in each group.

        Each curve shows the arithmetic mean of observed minus fitted
        downward distance in nanometres. Drops are aligned by retained
        sample index, starting at zero, without interpolation in time.

        Parameters
        ----------
        by : list of str, optional
            Group on azimuth, optionally followed by seance and series.
            The default uses all three columns.

        Returns
        -------
        list of (str, matplotlib.figure.Figure)
            Group names and figures in group order. Fully rejected groups
            produce no figure. The caller can save each figure directly.

        Raises
        ------
        ValueError
            If accepted drops in a group have different residual counts.

        Examples
        --------
        Save one mean residual plot per series for the sessions in
        ``sessions/``.

        .. code-block:: python

            from gmeterpy.meters.gabl import GABLProject

            project = GABLProject.load("sessions")
            project.proc_drops(progress=False)
            project.filter()
            for name, figure in project.plot_residuals():
                figure.savefig(f"{name}.png")
        """
        from matplotlib.figure import Figure

        if by is None:
            by = ["azimuth", "seance", "series"]
        plots = []
        for name, residuals in self.get_residuals(by=by):
            if not residuals:
                continue

            mean_nm = np.mean(residuals, axis=0) * 1e9
            fig = Figure(figsize=(14, 6))
            ax = fig.subplots()
            ax.plot(np.arange(len(mean_nm)), mean_nm)
            ax.set_xlim(0, len(mean_nm))
            ax.set_xlabel("Retained sample index")
            ax.set_ylabel("Residuals [nm]")
            ax.grid()
            fig_name = "_".join(str(x) for x in name)
            plots.append((fig_name, fig))
        return plots

    def h_eff(self, by=None):
        if by is None:
            by = ["seance", "series"]
        data = pd.DataFrame()
        for _, group in self._data.reset_index(drop=False).groupby(by):
            group = group.copy()
            h0 = 0.5 * group.v0.mean() ** 2 / (group.g.mean() * 10**-8)
            h_eff = group.meter_height.mean() - h0 - group.h1.mean()
            group["h0"] = h0
            group["h_eff"] = h_eff
            data = pd.concat([data, group], ignore_index=True)
        self._data = data.set_index("time")

    def report(self):
        """Write the drop and occupation tables and ocean loading provenance.

        Returns
        -------
        None
            Overwrites ``drops.txt``, ``set.txt``, ``azimuths.txt`` and
            ``final.txt`` in the working directory. Session summaries, if
            available, are written to ``seances.txt``. Each run replaces
            ``ocean_loading.json`` with the source of the current ``c_ocean``
            correction, UTC observation span and SHA-256 digests of the
            tables written by this call.

        Raises
        ------
        RuntimeError
            If the current drop table has no processed occupation. Call
            `reprocess` after editing corrections.
        ValueError
            If reviewed drop decisions or counts no longer match the
            occupation, station fields in the drop table are inconsistent,
            a supplied station coordinate is nonfinite, PROLET samples
            do not cover the drops or a replay lacks the matching Ocean column.
        OSError
            If the output files cannot be written or read for hashing.

        Notes
        -----
        The tables give pressure in mmHg and pole coordinates in arcseconds.
        For a height transfer, ``h_eff`` retains the original geometry
        and ``reference_height_m`` identifies the target. The JSON report
        records the station, local datum, polynomial and coverage.
        Use separate directories when comparing solutions. Averaging by
        azimuth alone leaves any earlier ``seances.txt`` untouched.

        A modelled solution includes the station geometry, downward
        gravity coefficients in µGal, prediction settings and actual
        Earth orientation data. A PROLET series retains the file digest,
        selected component and any BODY loading declaration. Other active
        values are marked supplied. An omitted ``c_ocean`` means there was
        no separate ocean correction. Loading can still be embedded in
        ``body_tide``. The report reads the active sources without evaluating
        the models again. Incomplete pairs and directions without accepted
        drops are identified in the azimuth report.
        """
        if self._set is None or self._set._final is None:
            raise RuntimeError("Calculate means and process the occupation first.")

        data = processing._reviewed_drops(
            self._reporting_data(), self._set._data.index.names
        )
        if not self._drop_decisions().equals(self._set._decisions):
            raise ValueError(
                "GABL drop decisions changed. Recalculate the occupation before reporting."
            )

        counts = (data.accepted.sum(), (~data.accepted).sum())
        processing._check_counts(self._set._data, *counts)
        processing._check_counts(self._set._final, *counts)
        data = data.reset_index(drop=True)
        corrs = sorted(self._gravity_terms())
        reference = ["reference_height_m"] if self._transfer is not None else []

        cols = [
            "seance",
            "azimuth",
            "series",
            "nn",
            "time",
            "doy",
            "year",
            "g",
            "err",
            *corrs,
            *(["g_before_transfer", "extrapolated"] if reference else []),
            *reference,
            "g_result",
            "xp",
            "yp",
            "pres",
            "temp",
            "h_eff",
            "v0",
            "accepted",
        ]

        pd.options.display.float_format = "{:.2f}".format
        with open("drops.txt", "w") as f:
            f.write(
                data[cols]
                .sort_values("time")
                .set_index(["azimuth", "seance", "series", "nn"])
                .to_string(formatters=_formatters, sparsify=False)
            )

        with open("set.txt", "w") as f:
            f.write(self._set._data.to_string(formatters=_formatters))

        if self._set._seances is not None:
            cols = [
                "date",
                "time",
                "g_result",
                "err",
                "stdev",
                "xp",
                "yp",
                "pres",
                "temp",
                "h_eff",
                *reference,
                "v0",
                "set",
                "accepted",
                "rejected",
            ]

            with open("seances.txt", "w") as f:
                f.write(
                    self._set._seances[cols]
                    .sort_values("time")
                    .to_string(formatters=_formatters)
                )

        cols = [
            "azimuth",
            "date",
            "time",
            "g_result",
            "err",
            "stdev",
            "xp",
            "yp",
            "pres",
            "temp",
            "h_eff",
            *reference,
            "v0",
            "set",
            "accepted",
            "rejected",
        ]

        with open("azimuths.txt", "w") as f:
            f.write(
                self._set._azimuths[cols]
                .sort_values("time")
                .set_index("azimuth")
                .to_string(formatters=_formatters)
            )
            f.write("\n\n")
            cols.remove("stdev")
            f.write(
                self._set._directions[cols]
                .sort_values("time")
                .set_index("azimuth")
                .to_string(formatters=_formatters)
            )
            f.write("\n\n")
            for note in self._set._direction_notes():
                f.write(f"{note}\n\n")
            if self._set._t_test is not None:
                t_exp, pval, t_crit, _dof, passed = self._set._t_test
                f.write("Welch's t-test\n")
                f.write(f"t = {t_exp:.3f}, p-value = {pval:.3f}\n")
                if t_crit is None:
                    f.write("Legacy critical value undefined for two accepted drops.\n")
                else:
                    f.write(f"t_critical = {t_crit:.3f}\n")
                f.write(
                    "Passed (p-value > 0.05)" if passed else "Failed (p-value <= 0.05)"
                )
                f.write("\n\n")
            f.write(self._set._final[cols[1:]].to_string(formatters=_formatters))

        with open("final.txt", "w") as f:
            f.write(self._set._final[cols[1:]].to_string(formatters=_formatters))

        write_ocean_report(self)


class GABLSet:
    def __init__(self, data, *, transfer=None):
        self._decisions = None
        self._data = data
        self._transfer = transfer
        if transfer is not None:
            self._data["reference_height_m"] = transfer.target_m
        self._seances = None
        self._azimuths = None
        self._directions = None
        self._t_test = None
        self._final = None

    def _direction_notes(self):
        """Describe partial or fully rejected pairs in the CLI and text report."""
        contributing = set(self._azimuths.loc[self._azimuths.accepted > 0, "azimuth"])
        for pair in self._directions.azimuth:
            label = "-".join(pair.upper())
            present = contributing.intersection(pair)
            if not present:
                yield f"{label} pair has no accepted drops."
            elif len(present) == 1:
                yield f"Incomplete {label} pair. Only {present.pop().upper()} contributes."

    def proc(self):
        """Combine the group means and retain all GABL occupation tables.

        Returns
        -------
        None
            Stores session, azimuth, direction and final gravity estimates
            in µGal, with accepted and rejected counts. A comparison is
            available only when both directions contribute.

        Raises
        ------
        ValueError
            If no group contributes or a contributing group has fewer
            than two accepted drops or an invalid gravity or standard error.
        """
        result = processing.process_occupation(self._data)
        if self._transfer is not None:
            for table in (
                result.seances,
                result.azimuths,
                result.directions,
                result.final,
            ):
                if table is not None:
                    table["reference_height_m"] = self._transfer.target_m
            result.final["height_datum"] = self._transfer.profile.height_datum
        self._seances = result.seances
        self._azimuths = result.azimuths
        self._directions = result.directions
        self._t_test = result.t_test
        self._final = result.final
