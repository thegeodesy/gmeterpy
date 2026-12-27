"""Fitted observations and evaluated occupation results in ordinary data records."""

from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from uuid import UUID

import numpy as np
import pandas as pd
from thegeodesy import u

from gmeterpy.io._units import read_unit
from gmeterpy.meters.freefall import finite_speed_of_light_correction
from gmeterpy.meters.gabl import corrections
from gmeterpy.meters.gabl._height import HeightTransfer
from gmeterpy.meters.gabl._pressure import ATMOSPHERE
from gmeterpy.meters.gabl.identity import GABLAcquisition, _check_id
from gmeterpy.meters.gabl.processing import OccupationResult
from gmeterpy.meters.gabl.uncertainty import _fit_factors
from gmeterpy.models.polar_motion import polar_motion_correction


@dataclass(frozen=True, eq=False)
class FittedDrop:
    """Retained observations and diagnostics of one successful trajectory fit.

    Attributes
    ----------
    id : tuple
        Original session, series and drop number.
    position : int
        Zero-based position in the original set of fits, even after a split.
    time, distance : ndarray
        Paired retained crossings in seconds and metres, positive down.
        Time refers to the retained origin. Add `time_offset` in seconds
        to recover the original elapsed times.
    time_offset : float
        Elapsed time removed from the start, in seconds.
    metadata : dict
        Observation fields, including the original UTC epoch.
    results : dict
        Fitted quantities as in `FreeFallDrop.fit`, including downward
        gravity and its fit standard error in µGal.
    params, bse, covariance : ndarray
        Three coefficients, their standard errors and the (3, 3)
        covariance in velocity, acceleration, position order. Each axis
        uses SI units (m/s, m/s², m), including the acceleration.
    residuals : ndarray
        Observed minus fitted distance in metres for usable crossings.
    omitted : tuple
        Zero-based indices in the retained window omitted by OLS.
    weights, history : ndarray or None, dict or None
        Final robust weights and convergence diagnostics for RLM.
    observation_id : str or None
        Fingerprint of the original untrimmed observation, if recorded.
    """

    id: tuple
    position: int
    time: np.ndarray
    distance: np.ndarray
    time_offset: float
    metadata: dict
    results: dict
    params: np.ndarray
    bse: np.ndarray
    covariance: np.ndarray
    residuals: np.ndarray
    omitted: tuple
    weights: np.ndarray | None
    history: dict | None
    observation_id: str | None = None

    @classmethod
    def _capture(cls, fit, key, position):
        drop = fit.model
        stats = fit.stats_results
        weights = getattr(stats, "weights", None)
        return cls(
            key,
            int(position),
            np.array(drop.time, copy=True),
            np.array(drop.distance, copy=True),
            drop._gabl_time_offset,
            deepcopy(drop._meta),
            deepcopy(fit.results),
            np.array(stats.params, copy=True),
            np.array(stats.bse, copy=True),
            np.array(stats.cov_params(), copy=True),
            np.array(stats.resid, copy=True),
            tuple(getattr(stats.model.data, "missing_row_idx", ())),
            None if weights is None else np.array(weights, copy=True),
            deepcopy(getattr(stats, "fit_history", None)),
            getattr(drop, "_gabl_observation_id", None),
        )

    def _validate(self):
        _check_id(self.observation_id)
        count = len(self.time)
        if (
            count < 4
            or self.time.shape != (count,)
            or self.distance.shape != (count,)
            or self.params.shape != (3,)
            or self.bse.shape != (3,)
            or self.covariance.shape != (3, 3)
            or self.residuals.shape != (count - len(self.omitted),)
            or (self.weights is not None and self.weights.shape != self.residuals.shape)
            or len(set(self.omitted)) != len(self.omitted)
            or any(i < 0 or i >= count for i in self.omitted)
        ):
            raise ValueError(f"Inconsistent trajectory dimensions for {self.id}")
        if (
            self.results["drop_duration"] != self.time[-1]
            or self.results["v0"] != self.params[0]
            or self.results["g0"] != self.params[1] * 1e8
            or self.results["z0"] != self.params[2]
            or self.results["err"] != self.bse[1] * 1e8
        ):
            raise ValueError(f"Inconsistent trajectory fit for {self.id}")


_PROVIDERS = {
    "pressure": ATMOSPHERE[0],
    "vacuum": corrections._vacuum,
    "light": finite_speed_of_light_correction,
    "pole": polar_motion_correction,
    "iers": corrections.polar_motion,
    "solid_earth": corrections.solid_earth_tide,
    "ocean": corrections.ocean_loading,
}


def _correction(source, bindings):
    """Describe a provider without retaining an executable callable."""
    constants = {}
    if isinstance(source, partial) and not source.args:
        constants = source.keywords
        source = source.func
    if not callable(source):
        return {"kind": "supplied", "value": deepcopy(source)}
    kind = next((key for key, func in _PROVIDERS.items() if source is func), "custom")
    record = {
        "kind": kind,
        "bindings": deepcopy(bindings),
        "constants": deepcopy(constants),
    }
    if kind == "custom":
        record["label"] = getattr(source, "__qualname__", type(source).__name__)
    return record


@dataclass(frozen=True, eq=False)
class GABLFittedState:
    """Detached fitted occupation for inspection, including rejected drops.

    Use `GABLProject.fitted_state` to capture a completed reduction.
    The tables, arrays and mappings belong to this copy. Treat them as
    read-only when using the result as a scientific record.

    Attributes
    ----------
    source_id, fit_count : UUID, int
        Identity and size of the original fitted collection.
    inventory, fits : pandas.DataFrame, tuple of FittedDrop
        Acquisition identities and relative source labels in fit order.
        Only retained crossings are available.
    fit_basis : ndarray
        Signed velocity and gravity factors in fit order, shape (n, 2, 2).
        Each factor times its transpose gives the corresponding SI
        covariance. Its columns identify the same errors across revisions.
    data, units : pandas.DataFrame, dict
        Current observations and signed corrections before height transfer.
        The UTC index can repeat. The `_drop_index` column points into
        `fits`. Units describe the numerical columns.
    metadata, column_metadata : dict
        Project and physical input provenance, including clock offset
        when known and model metadata supplied by correction providers.
    settings : dict
        Fit model, discarded crossing counts, downward gradient (s⁻²),
        light sampling, clipping limit and grouping choices.
    corrections, samples : dict
        Active sources in summation order and retained PROLET grids.
        Evaluated corrections in `data` add to downward gravity in µGal.
    transfer : HeightTransfer or None
        Profile, height in metres above the local datum and coverage policy.
    drop_review, contributions, group_means : pandas.DataFrame
        Decisions, original IDs, weights, signed contributions and group
        results in the current reduction, including any height transfer.
    occupation : OccupationResult
        Bearing and direction summaries and final gravity in µGal.
    """

    source_id: UUID
    fit_count: int
    inventory: pd.DataFrame
    fits: tuple[FittedDrop, ...]
    fit_basis: np.ndarray
    data: pd.DataFrame
    units: dict
    metadata: dict
    column_metadata: dict
    settings: dict
    corrections: dict
    samples: dict
    transfer: HeightTransfer | None
    drop_review: pd.DataFrame
    contributions: pd.DataFrame
    group_means: pd.DataFrame
    occupation: OccupationResult

    def __post_init__(self):
        # Standalone states and embedded revisions through version 4
        # stored the vacuum channel scales as scalar physical quantities.
        units = self.units.copy()
        for key, unit in units.items():
            if isinstance(unit, u.Quantity):
                if unit.ndim or not np.isrealobj(unit.magnitude):
                    raise ValueError("Invalid GABL column scale")
                scale = float(unit.magnitude)
                units[key] = read_unit({"scale": scale, "powers": []}) * unit.units
        object.__setattr__(self, "units", units)

    @property
    def acquisition(self) -> GABLAcquisition:
        """Original observations in fit order, before any crossing exclusions."""
        return GABLAcquisition(
            tuple(fit.id for fit in self.fits),
            tuple(fit.observation_id for fit in self.fits),
        )

    @classmethod
    def _capture(cls, project, *, shared=None, recorded=None):
        if project.occupation is None or not project._drops:
            raise RuntimeError(
                "Process a fitted GABL occupation before capturing state"
            )
        # A saved revision owns the original tables, including any differences
        # from what a newer version would compute with the same observations.
        results = project if recorded is None else recorded
        rows = results.drop_contributions
        review = results.drop_review
        inventory = project.inventory
        if shared is None:
            fits = tuple(
                FittedDrop._capture(fit, key, position)
                for fit, key, position in zip(
                    project._drops, inventory.id, project._fit_positions, strict=True
                )
            )
            basis = _fit_factors(project._drops)
        else:
            if (
                project._source_id != shared.source_id
                or project._fit_count != shared.fit_count
                or not inventory.equals(shared.inventory)
                or not np.array_equal(
                    project._fit_positions, [fit.position for fit in shared.fits]
                )
            ):
                raise ValueError("Revisions must share the same fitted observations")
            fits, basis = shared.fits, shared.fit_basis
        settings = dict(
            project._fit_settings,
            gradient=project._fit_gradient,
            **project._reduction._asdict(),
        )
        result = cls(
            project._source_id,
            project._fit_count,
            inventory,
            fits,
            basis,
            project.data.copy(),
            deepcopy(project.units),
            deepcopy(project.meta),
            deepcopy(project._column_meta),
            settings,
            {k: _correction(*term) for k, term in project.corrections.items()},
            deepcopy(project._prolet_samples),
            deepcopy(project._transfer),
            review,
            rows,
            project.group_means.copy(),
            deepcopy(project.occupation),
        )
        result._validate()
        return result

    def _validate(self):
        keys = [fit.id for fit in self.fits]
        positions = [fit.position for fit in self.fits]
        indices = self.data["_drop_index"]
        if (
            not keys
            or len(set(keys)) != len(keys)
            or len(set(positions)) != len(keys)
            or min(positions) < 0
            or max(positions) >= self.fit_count
            or not pd.api.types.is_integer_dtype(indices)
            or sorted(indices) != list(range(len(keys)))
            or self.inventory.id.tolist() != keys
        ):
            raise ValueError("Invalid GABL fit identities or positions")
        order = [keys[i] for i in indices]
        for table in (self.contributions, self.drop_review):
            if (
                table.id.tolist() != order
                or not pd.Index(table.time).equals(self.data.index)
                or not np.array_equal(table.accepted, self.data.accepted)
            ):
                raise ValueError("GABL results disagree with fitted observation rows")
        for fit in self.fits:
            fit._validate()
        if self.fit_basis.shape != (len(keys), 2, 2):
            raise ValueError("Invalid trajectory source dimensions")
        # Allow roundoff in the eigendecomposition and two-term product,
        # relative to each covariance block's largest entry.
        cov = np.array([fit.covariance[:2, :2] for fit in self.fits])
        discrepancy = self.fit_basis @ self.fit_basis.transpose(0, 2, 1) - cov
        bound = 32 * np.finfo(float).eps * np.max(np.abs(cov), axis=(1, 2))
        if not np.all(np.max(np.abs(discrepancy), axis=(1, 2)) <= bound):
            raise ValueError("Trajectory source basis disagrees with fit covariance")
        for name in ("g", "err", "v0", "z0", "h1", "drop_duration"):
            field = "g0" if name == "g" else name
            expected = [self.fits[i].results[field] for i in indices]
            if not np.array_equal(self.data[name], expected, equal_nan=True):
                raise ValueError(f"GABL {name} differs from fitted observations")

    def save(self, path, *, overwrite: bool = False) -> None:
        """Save the fitted occupation for later offline inspection.

        Parameters
        ----------
        path : str or path-like
            Standalone GABL file in an existing directory. The filename
            is arbitrary. Source labels in the inventory are descriptive.
        overwrite : bool, optional
            Replace an existing file only after a successful write.
            The default protects existing files.

        Raises
        ------
        FileExistsError, OSError
            If the destination exists without permission to replace it,
            or the archive cannot be written.
        TypeError, ValueError
            For unsupported metadata or inconsistent fitted records.

        Notes
        -----
        Stores the retained observations, diagnostics, evaluated corrections
        and nominal tables. Custom executable providers are excluded.
        The file includes station and instrument metadata. Share only
        observations and models that you have permission to distribute.
        """
        from gmeterpy.io import _gabl

        self._validate()
        _gabl.save(path, "fitted", self, overwrite=overwrite)

    @classmethod
    def load(cls, path) -> "GABLFittedState":
        """Read a previously saved fitted occupation without running a reduction.

        Parameters
        ----------
        path : str or path-like
            File created by `save`. The native acquisition and correction
            files need not be present. Use files from trusted sources.

        Returns
        -------
        GABLFittedState
            Retained fits and stored numerical results in their original
            units and order. Reading does not repeat screening or fitting.

        Raises
        ------
        OSError
            If the input cannot be read.
        ValueError
            For an unsupported version, corrupt archive or inconsistent
            fit identities. Checksums detect accidental damage and do
            not establish the author's identity.
        """
        from gmeterpy.io import _gabl

        state = _gabl.load(path, "fitted")
        if not isinstance(state, cls):
            raise ValueError("Expected a fitted GABL state")
        state._validate()
        return state

    def fit_for(self, drop_id: tuple) -> FittedDrop:
        """Find a retained fit by original observation identity.

        Parameters
        ----------
        drop_id : tuple
            Original `(seance, series, nn)` from `inventory`.

        Returns
        -------
        FittedDrop
            The record owned by this state, including excluded fits.

        Raises
        ------
        KeyError
            If the ID does not occur in the fitted collection.
        """
        for fit in self.fits:
            if fit.id == drop_id:
                return fit
        raise KeyError(drop_id)
