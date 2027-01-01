"""First-order GABL propagation at the observed selection and weights."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from uuid import UUID

import numpy as np
import pandas as pd
from scipy import sparse
from thegeodesy import u
from thegeodesy.metrology import Quantity, Source, UncertaintyBudget, propagate

from gmeterpy.meters.freefall import finite_speed_of_light_correction
from gmeterpy.meters.freefall.effective_height import (
    free_fall_effective_measurement_height,
)
from gmeterpy.meters.gabl import _repeatability
from gmeterpy.meters.gabl._pressure import FACTOR, PRESSURE, drop_order, pressure_inputs
from gmeterpy.meters.gabl.calibration import CalibrationSchedule, assignment_table
from gmeterpy.meters.gabl.comparison import GABLComparison
from gmeterpy.meters.gabl.corrections import _vacuum
from gmeterpy.models.atmosphere import normal_pressure

_SPEED = u.m / u.s
_ACCEL = u.m / u.s**2


@dataclass(frozen=True, kw_only=True)
class UncertaintyInputs:
    """Declare calibration and model errors without changing nominal gravity.

    Parameters
    ----------
    laser_scale, clock_scale : Quantity or CalibrationSchedule, optional
        Wavelength and counter frequency ratios with nominal value one.
        Supply relative standard uncertainties. Neither changes UTC epochs.
    barometer, baro_factor : Quantity or CalibrationSchedule, optional
        Zero-centred pressure and coefficient errors for the built-in
        atmosphere model, e.g. mmHg and µGal/mmHg. The reference atmosphere
        and station elevation are held fixed. Omit each input already
        supplied through `GABLProject.revise_pressure`.
    vacuum_pressure, vacuum_coefficient : Quantity or CalibrationSchedule, optional
        Zero-centred gauge and aerodynamic coefficient errors, in pressure
        and acceleration per pressure. Supply both or give the uncertainty
        of the entire vacuum correction in ``corrections``.
    corrections : mapping of str to Quantity, optional
        Zero-centred errors of active signed terms in gravity units.
        For the built-in atmosphere and light terms these are optional
        residual errors beyond propagation of the physical inputs. Other
        entries describe the full error of the applied correction.
    drop_ids : sequence of tuple, optional
        For vector errors provide one original ID per element, including
        rejections. Each ID is ``(seance, series, nn)``. Scalars apply to
        every drop. Use a shared scalar plus a vector for offset and noise.
    setup_errors : Quantity or mapping, optional
        Common zero-centred setup height error in length units, or one
        scalar per session name. Unspecified sessions remain unresolved.
    target_error : Quantity, optional
        Zero-centred length error of the reporting height, held fixed by
        default. Reuse a setup source here to represent a common datum.
    profile_errors : Quantity, optional
        Vector of zero-centred errors in the linear and higher profile
        coefficients, in ascending order. Express the polynomial in powers
        of ``h / (1 m)``, so each element is in µGal. Use ``covariance``
        in µGal² for correlated coefficients. The intercept cancels.
    reference : str, optional
        Calibration certificate, model reference or scenario description.
    repeatability : RepeatabilityModel, optional
        Fixed, additional drop and series variance components assigned
        by `GABLRevision.with_repeatability`. Absent by default.

    Notes
    -----
    The default budget tracks omitted instrument and correction errors
    separately for each fitted drop so they cannot cancel across rows.
    Supply a scalar for an explicitly common error. Use `Quantity.exact`
    or ordinary Pint quantities to explicitly condition on known inputs.
    Reuse a quantity to preserve correlations. Distinct supplied quantities
    are independent even when labelled identically. Uncertainty inputs
    describe errors about the existing reduction. Revise observations or
    correction settings separately to change nominal values.

    A `CalibrationSchedule` binds the named input to dated certificates
    using the UTC drop epochs, independently of `drop_ids`. Every drop,
    including each exclusion, must have exactly one applicable certificate.
    """

    laser_scale: Quantity | CalibrationSchedule | None = None
    clock_scale: Quantity | CalibrationSchedule | None = None
    barometer: Quantity | CalibrationSchedule | None = None
    baro_factor: Quantity | CalibrationSchedule | None = None
    vacuum_pressure: Quantity | CalibrationSchedule | None = None
    vacuum_coefficient: Quantity | CalibrationSchedule | None = None
    corrections: Mapping[str, Quantity] = field(default_factory=dict)
    drop_ids: tuple | None = None
    setup_errors: Quantity | Mapping | None = None
    target_error: Quantity | None = None
    profile_errors: Quantity | None = None
    reference: str = ""
    repeatability: _repeatability.RepeatabilityModel | None = None


@dataclass(frozen=True)
class GABLEstimate:
    """Detached occupation estimate and its conditional uncertainty.

    Attributes
    ----------
    gravity : Quantity
        Downward gravity in µGal at the effective heights or transferred
        to ``reference_height``. Its nominal value is the production result.
    statistical_error : pint.Quantity
        Original scatter-based standard error in µGal, reported separately.
    drop_gravity, group_gravity : Quantity
        Corrected gravity vectors for accepted drops and contributing
        groups. Use ``covariance`` with another quantity to inspect dependence.
    drop_ids, group_ids : tuple
        Identifiers in the order of the corresponding vector.
    reference_height : pint.Quantity or None
        Common height in metres, if a transfer was applied.
    reference : str
        Description supplied with the uncertainty inputs.
    input_ids, weights : tuple
        All original drop identifiers in input order and corresponding
        dimensionless weights. Rejected drops have weight zero.
    pressure, baro_factor : Quantity or None
        Inputs of the built-in pressure correction in mmHg and µGal/mmHg,
        including errors in ``input_ids`` order. None for other models.
    station, height_datum : str or None
        Station name and declared local height datum, if available.
    """

    gravity: Quantity
    statistical_error: u.Quantity
    drop_gravity: Quantity
    group_gravity: Quantity
    drop_ids: tuple
    group_ids: tuple
    reference_height: u.Quantity | None
    reference: str
    input_ids: tuple
    weights: tuple
    pressure: Quantity | None
    baro_factor: Quantity | None
    station: str | None
    height_datum: str | None
    _source_id: UUID = field(repr=False)
    _assignments: tuple = field(default=(), repr=False)

    @property
    def calibration_assignments(self) -> pd.DataFrame:
        """Return the certificate applied to each drop and scheduled input.

        The detached table identifies each original drop, its UTC epoch,
        instrument, configuration, parameter, document, issue, validity
        interval and reference. Unscheduled inputs have no rows.
        """
        return assignment_table(self._assignments)

    @property
    def uncertainty_budget(self) -> UncertaintyBudget:
        """First-order contributions to the occupation result in µGal."""
        return self.gravity.uncertainty

    def compare(self, before: "GABLEstimate") -> GABLComparison:
        """Compare this reduction with a previous estimate of the same drops.

        Parameters
        ----------
        before : GABLEstimate
            Baseline derived from the same fits. Reuse calibration quantities
            for sources common to both solutions. Independent quantities
            with the same label remain independent.

        Returns
        -------
        GABLComparison
            Current minus baseline gravity in µGal, its conditional budget
            and the changes attributable to individual drops.

        Raises
        ------
        ValueError
            If the original fits, drop sets, station or declared height
            datums differ. Equal drop IDs alone do not establish a pairing.

        Examples
        --------
        Compare two calibration assessments without changing nominal gravity.
        The new frequency certificate is independent of the first.

        .. code-block:: python

            from dataclasses import replace
            from thegeodesy.metrology import Quantity
            from gmeterpy.meters.gabl import UncertaintyInputs

            initial = UncertaintyInputs(clock_scale=Quantity(1, uncertainty=1e-9))
            update = replace(initial, clock_scale=Quantity(1, uncertainty=5e-10))
            difference = project.estimate(update).compare(project.estimate(initial))
            print(difference.gravity.nominal, difference.uncertainty_budget.std)
        """
        return GABLComparison(before, self)


def _error(value, unit, name, *, nominal=0, scope=None, size=None):
    """Bind an input to a physical unit, requiring its nominal value to agree."""
    if value is None:
        # One fitted collection can own several unresolved inputs. Give
        # each input a stable role within its collection across revisions.
        source = Source(name, False, scope)
        n = 1 if size is None else size
        base = nominal if size is None else np.full(size, nominal)
        value = Quantity.from_responses(
            base * unit, {source: sparse.eye(n, format="csr")}
        )
    elif not isinstance(value, Quantity):
        value = Quantity.exact(value)
    value = value.to(unit)
    if np.any(value.nominal.magnitude != nominal):
        raise ValueError(f"{name} must have nominal value {nominal} in {unit}")
    if size is not None and value.nominal.shape != (size,):
        raise ValueError(f"Expected {size} elements for {name}")
    return value - nominal * unit if nominal else value


class _Inputs:
    """Resolve vectors by drop identity and dated certificates by epoch."""

    def __init__(self, project, inputs, rows):
        self.scope = project._source_id
        self.sources = project._uncertainty_sources
        self.positions = project._fit_positions[project.data["_drop_index"].to_numpy()]
        self.count = project._fit_count
        self.settings = inputs
        self.epochs = project.data.index
        self.ids = tuple(rows.id)
        self.assignments = []
        self.index = (
            None if inputs.drop_ids is None else drop_order(inputs.drop_ids, rows.id)
        )
        self.pressure, self.baro_factor = pressure_inputs(project, rows, self)

    def error(self, name, unit, *, nominal=0, correction=False):
        if correction:
            term = self.settings.corrections.get(name)
        else:
            term = getattr(self.settings, name, None)
            if isinstance(term, CalibrationSchedule):
                if term.parameter != name:
                    raise ValueError(f"Expected a calibration schedule for {name}")
                values, assignments = term._resolve(self.epochs, self.ids)
                self.assignments.extend(assignments)
                return _error(values, unit, name, nominal=nominal)
        if term is None:
            errors = _error(
                None,
                unit,
                name,
                nominal=nominal,
                scope=(
                    self.sources.get((name, correction), self.scope),
                    name,
                    correction,
                ),
                size=self.count,
            )
            return errors[self.positions]
        result = _error(term, unit, name, nominal=nominal)
        if result.nominal.ndim == 0:
            return result
        if self.index is None or len(self.index) != result.nominal.size:
            raise ValueError(f"Supply drop_ids for the vector of {name} errors")
        return result[self.index]


def _fit_factors(fits, accepted=None):
    """Keep the same two source directions per fit across independent restores."""
    if all(hasattr(fit, "_gabl_basis") for fit in fits):
        root = np.array([fit._gabl_basis for fit in fits])
        if accepted is not None:
            root[~accepted] = 0
        return root
    cov = np.array([fit.stats_results.cov_params()[:2, :2] for fit in fits])
    if accepted is not None:
        cov[~accepted] = 0
    if not np.isfinite(cov).all():
        raise ValueError("Nonfinite trajectory fit covariance")
    # A two-column factor per drop keeps the g-v cross term through the
    # light correction and effective height. Preserve columns across splits.
    values, vectors = np.linalg.eigh(cov)
    if np.any(values[:, 0] < -16 * np.finfo(float).eps * values[:, 1]):
        raise ValueError("Invalid trajectory fit covariance")
    return vectors * np.sqrt(np.maximum(0, values))[:, None, :]


def _trajectory_errors(project, rows, inputs):
    """Project the joint velocity and gravity fit covariance in SI units."""
    fits = [project._drops[i] for i in project.data["_drop_index"]]
    selected = (
        rows.accepted.to_numpy(dtype=bool) if project.height_profile is None else None
    )
    root = _fit_factors(fits, selected)
    n = len(fits)
    columns = (2 * inputs.positions[:, None] + np.arange(2)).ravel()
    source = Source("trajectory fits", True, inputs.scope)

    def component(i, unit):
        matrix = sparse.csr_matrix(
            (root[:, i, :].ravel(), columns, np.arange(0, 2 * n + 1, 2)),
            shape=(n, 2 * inputs.count),
        )
        return Quantity.from_responses(np.zeros(n) * unit, {source: matrix})

    if project._fit_gradient != 0:
        raise ValueError("Scale propagation requires a zero-gradient GABL fit")
    for column, key in (("g", "g0"), ("v0", "v0"), ("drop_duration", "drop_duration")):
        if not np.array_equal(project.data[column], [fit.results[key] for fit in fits]):
            raise ValueError(f"GABL {column} differs from the fitted trajectories")

    # At fixed fringe indices and counter readings g scales as LF²,
    # v as LF and duration as 1/F. L and F denote wavelength and frequency.
    laser = inputs.error("laser_scale", u.dimensionless, nominal=1)
    clock = inputs.error("clock_scale", u.dimensionless, nominal=1)
    g = project.quantity("g").to(_ACCEL)
    v = project.quantity("v0").to(_SPEED)
    t = project.quantity("drop_duration").to(u.s)
    dg = component(1, _ACCEL) + (laser + clock * 2) * g
    dv = component(0, _SPEED) + (laser + clock) * v
    dt = -clock * t
    return (g, v, t), (dg, dv, dt)


def _differentiate(function, arguments, errors, unit):
    """Complex steps for analytic rational models, avoiding subtraction."""
    terms = []
    for i, error in enumerate(errors):
        args = list(arguments)
        step = 1e-24
        args[i] = args[i] + 1j * step * args[i].units
        derivative = function(*args).m_as(unit).imag / step
        terms.append((error, sparse.diags(derivative, format="csr")))
    return propagate(np.zeros(len(arguments[0])) * unit, *terms)


def _geometry(project, arguments, errors):
    """Differentiate the series height using all fits, including exclusions."""
    g, v, t = arguments
    dg, dv, dt = errors
    distance = _differentiate(
        free_fall_effective_measurement_height, (v, t), (dv, dt), u.m
    )
    groups, keys = pd.factorize(
        pd.MultiIndex.from_frame(project.data[["seance", "series"]])
    )
    n = len(g)
    membership = sparse.csr_matrix(
        (np.ones(n), (np.arange(n), groups)), shape=(n, len(keys))
    )
    average = sparse.diags(1 / np.bincount(groups)) @ membership.T
    ratio = (average @ v.magnitude) / (average @ g.magnitude)
    # H = mean(setup) - mean(v)²/(2 mean(g)) - mean(fall distance).
    levels = project.quantity("meter_height").m_as(u.m)
    fall = free_fall_effective_measurement_height(v, t).m_as(u.m)
    expected = average @ (levels - fall) - 0.5 * ratio * (average @ v.magnitude)
    # The sparse and pandas means accumulate terms in different orders.
    if not np.allclose(
        project._transfer.heights(project), expected[groups], rtol=0, atol=1e-12
    ):
        raise ValueError("Expected effective heights from the original fitted series")
    derivative_v = -sparse.diags(ratio) @ average
    derivative_g = sparse.diags(0.5 * ratio**2) @ average
    series = propagate(
        np.zeros(len(keys)) * u.m,
        (dv, derivative_v),
        (dg, derivative_g),
        (distance, -average),
    )
    return propagate(np.zeros(n) * u.m, (series, membership))


def _height_error(project, inputs, rows, geometry):
    """Keep one coefficient vector per profile and one error per setup."""
    settings = inputs.settings
    vertical = project.height_profile
    source = rows.h_eff.to_numpy()
    target = project.reference_height.m_as(u.m)
    setups = settings.setup_errors
    if isinstance(setups, Mapping) or setups is None:
        setups = {} if setups is None else setups
        sessions = set(project.data.seance)
        if set(setups) - sessions:
            raise ValueError("Unknown setup session")
        for session in sorted(sessions):
            offset = _error(
                setups.get(session),
                u.m,
                f"setup {session}",
                scope=(inputs.scope, f"setup {session}"),
            )
            if offset.nominal.ndim != 0:
                raise ValueError("Expected scalar setup errors")
            geometry = geometry + offset * (rows.seance.to_numpy() == session).astype(
                float
            )
    else:
        offset = _error(setups, u.m, "setup")
        if offset.nominal.ndim != 0:
            raise ValueError("Expected a scalar setup error")
        geometry = geometry + offset

    coefficients = vertical.coefficients
    gradient = np.polynomial.Polynomial(coefficients).deriv()
    result = geometry * (-gradient(source) * u.uGal / u.m)
    if settings.target_error is not None:
        level = _error(settings.target_error, u.m, "target height")
        if level.nominal.ndim != 0:
            raise ValueError("Expected a scalar target error")
        result = result + level * (gradient(target) * u.uGal / u.m)

    powers = np.arange(1, len(coefficients))
    errors = _error(
        settings.profile_errors,
        u.uGal,
        "vertical profile",
        scope=(vertical._source_id, "vertical profile"),
        size=len(powers),
    )
    design = target**powers - source[:, None] ** powers
    return result + propagate(
        np.zeros(len(rows)) * u.uGal, (errors, sparse.csr_matrix(design))
    )


def _height_datum(project):
    """Require consistent local origins even before transferring a solution."""
    datum = project.meta.get("height_datum")
    if project.height_profile is not None:
        datum = project.height_profile.height_datum
    if "height_datum" in project.data:
        recorded = project.data.height_datum.dropna().unique()
        if len(recorded) > 1 or (
            len(recorded) and datum is not None and datum != recorded[0]
        ):
            raise ValueError("Conflicting GABL height datums")
        if len(recorded):
            datum = recorded[0]
    if datum is not None and (not isinstance(datum, str) or not datum.strip()):
        raise ValueError("Expected a nonempty GABL height datum")
    return datum


def _project_estimate(project, rows, drop_errors, inputs):
    """Project errors only, keeping the production order of nominal arithmetic."""
    accepted = rows.accepted.to_numpy(dtype=bool)
    active = rows.loc[accepted]
    drops = drop_errors.with_nominal(active.g_result.to_numpy() * u.uGal)
    means = project.group_means
    means = means.loc[means.accepted > 0]
    keys = project._reporting_data().loc[accepted, list(means.index.names)].copy()
    keys["azimuth"] = keys.azimuth.astype(str).str.strip().str.lower()
    index = pd.MultiIndex.from_frame(keys) if means.index.nlevels > 1 else keys.azimuth
    positions = means.index.get_indexer(index)
    if (positions < 0).any():
        raise ValueError("Accepted drops do not match the averaging groups")
    counts = means.accepted.to_numpy()
    average = sparse.csr_matrix(
        (1 / counts[positions], (positions, np.arange(len(active)))),
        shape=(len(means), len(active)),
    )
    groups = propagate(means.g_result.to_numpy() * u.uGal, (drops, average))
    weights = sparse.csr_matrix(active.weight.to_numpy()[None, :])
    gravity = propagate(project.gravity, (drops, weights))

    return GABLEstimate(
        gravity=gravity,
        statistical_error=project.occupation.final.err.item() * u.uGal,
        drop_gravity=drops,
        group_gravity=groups,
        drop_ids=tuple(active.id),
        group_ids=tuple(means.index),
        reference_height=project.reference_height,
        reference=inputs.settings.reference,
        input_ids=tuple(rows.id),
        weights=tuple(rows.weight),
        pressure=inputs.pressure,
        baro_factor=inputs.baro_factor,
        station=project.data.station.iloc[0] if "station" in project.data else None,
        height_datum=_height_datum(project),
        _source_id=inputs.scope,
        _assignments=tuple(inputs.assignments),
    )


def _physical_terms(project, inputs, arguments, errors):
    """Linearize only models with known inputs and declared conventions."""
    settings = inputs.settings
    result = errors[0].to(u.uGal)
    remaining = set(project.corrections)
    provider, binding = project.corrections.get("c_dop", (None, {}))
    light = provider.func if isinstance(provider, partial) else provider
    if light is finite_speed_of_light_correction:
        meta = project.metadata("c_dop")
        if not meta or not all(
            binding.get(k) == v
            for k, v in (
                ("gravity", "g"),
                ("initial_velocity", "v0"),
                ("drop_duration", "drop_duration"),
            )
        ):
            raise ValueError("Cannot resolve the fitted GABL light-time inputs")
        model = partial(
            light,
            schema=meta["schema"],
            beam_splitter_above=meta["beam_splitter_above"],
        )
        result = result + _differentiate(
            lambda *args: model(*args).quantity, arguments, errors, u.uGal
        )
        remaining.remove("c_dop")

    if inputs.pressure is not None:
        # Archive replay compares each signed response exactly. Keep the
        # original reciprocal of Pa per mmHg before multiplying the values.
        pa_to_mmhg = 1.0 / float((1 * PRESSURE).m_as(u.Pa))
        reference_pa = normal_pressure(project.quantity("height")).m_as(u.Pa)
        reference = (reference_pa * pa_to_mmhg) * PRESSURE
        atmosphere = inputs.baro_factor * (inputs.pressure - reference)
        result = result + (atmosphere - atmosphere.nominal)
        remaining.remove("c_atm")

    if settings.vacuum_pressure is not None or settings.vacuum_coefficient is not None:
        if settings.vacuum_pressure is None or settings.vacuum_coefficient is None:
            raise ValueError("Supply both vacuum inputs")
        if "c_vac" in settings.corrections or "c_vac" not in remaining:
            raise ValueError("Specify the active vacuum term only once")
        if project.corrections["c_vac"] != (_vacuum, {"x": "aero_coeff", "y": "vac"}):
            raise ValueError("Vacuum inputs require the built-in vacuum correction")
        result = result + inputs.error("vacuum_pressure", PRESSURE) * project.quantity(
            "aero_coeff"
        ).to(FACTOR)
        result = result + inputs.error("vacuum_coefficient", FACTOR) * project.quantity(
            "vac"
        ).to(PRESSURE)
        remaining.remove("c_vac")

    for name in project.corrections:
        if name in remaining or name in settings.corrections:
            result = result + inputs.error(name, u.uGal, correction=True)
    return result


def estimate(project, settings):
    """Build a detached, conditional result from the completed trajectory fits."""
    if project.occupation is None or not project._drops:
        raise RuntimeError(
            "Process a fitted GABL occupation before estimating uncertainty"
        )
    rows = project.drop_contributions
    selected, inputs = _drop_errors(project, settings, rows)
    return _project_estimate(project, rows, selected, inputs)


def _drop_errors(project, settings, rows):
    """Resolve shared sources for the supplied selection in project order."""
    if settings is None:
        settings = UncertaintyInputs()
    if not isinstance(settings, UncertaintyInputs):
        raise TypeError("Expected UncertaintyInputs")
    unused = set(settings.corrections) - project.corrections.keys()
    if unused:
        raise ValueError(f"Inactive correction errors: {sorted(unused)}")
    if project.height_profile is None and any(
        value is not None
        for value in (
            settings.profile_errors,
            settings.setup_errors,
            settings.target_error,
        )
    ):
        raise ValueError("Height errors require a transferred occupation")

    if rows.id.isna().any() or not rows.id.is_unique:
        raise ValueError("Expected unique GABL drop IDs")
    inputs = _Inputs(project, settings, rows)
    arguments, errors = _trajectory_errors(project, rows, inputs)
    corrected = _physical_terms(project, inputs, arguments, errors)
    if settings.repeatability is not None:
        corrected = corrected + _repeatability.errors(
            settings.repeatability, inputs, rows
        )

    # Exclude only after computing the series geometry from all trajectories.
    accepted = rows.accepted.to_numpy(dtype=bool)
    selected = corrected[accepted]
    if project.height_profile is not None:
        geometry = _geometry(project, arguments, errors)
        selected = selected + _height_error(
            project, inputs, rows.loc[accepted], geometry[accepted]
        )

    return selected, inputs
