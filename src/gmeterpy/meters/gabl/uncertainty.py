"""First-order GABL propagation at the observed selection and weights."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial

import numpy as np
import pandas as pd
from scipy import sparse

import gmeterpy.units as u
from gmeterpy.meters.freefall import finite_speed_of_light_correction
from gmeterpy.meters.freefall.effective_height import (
    free_fall_effective_measurement_height,
)
from gmeterpy.meters.gabl.corrections import _vacuum
from gmeterpy.models.atmosphere import atmospheric_pressure_correction, normal_pressure
from gmeterpy.uncertainty import Quantity, UncertaintyBudget
from gmeterpy.uncertainty.quantity import _combine, _Source

_SPEED = u.m / u.s
_ACCEL = u.m / u.s**2
_PRESSURE = u.cds.mmHg
_FACTOR = u.uGal / _PRESSURE


@dataclass(frozen=True, kw_only=True)
class UncertaintyInputs:
    """Declare calibration and model errors without changing nominal gravity.

    Parameters
    ----------
    laser_scale, clock_scale : Quantity, optional
        Wavelength and counter frequency ratios with nominal value one.
        Supply relative standard uncertainties. Neither changes UTC epochs.
    barometer, baro_factor : Quantity, optional
        Zero-centred pressure and coefficient errors for the built-in
        atmosphere model, e.g. mmHg and µGal/mmHg. The reference atmosphere
        and station elevation are held fixed.
    vacuum_pressure, vacuum_coefficient : Quantity, optional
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

    Notes
    -----
    The default budget tracks omitted instrument and correction errors
    separately for each fitted drop so they cannot cancel across rows.
    Supply a scalar for an explicitly common error. Use `Quantity.exact`
    or ordinary Astropy quantities to explicitly condition on known inputs.
    Reuse a quantity to preserve correlations. Distinct supplied quantities
    are independent even when labelled identically. Uncertainty inputs
    describe errors about the existing reduction. Revise observations or
    correction settings separately to change nominal values.
    """

    laser_scale: Quantity | None = None
    clock_scale: Quantity | None = None
    barometer: Quantity | None = None
    baro_factor: Quantity | None = None
    vacuum_pressure: Quantity | None = None
    vacuum_coefficient: Quantity | None = None
    corrections: Mapping[str, Quantity] = field(default_factory=dict)
    drop_ids: tuple | None = None
    setup_errors: Quantity | Mapping | None = None
    target_error: Quantity | None = None
    profile_errors: Quantity | None = None
    reference: str = ""


@dataclass(frozen=True)
class GABLEstimate:
    """Detached occupation estimate and its conditional uncertainty.

    Attributes
    ----------
    gravity : Quantity
        Downward gravity in µGal at the effective heights or transferred
        to ``reference_height``. Its nominal value is the production result.
    statistical_error : astropy.units.Quantity
        Original scatter-based standard error in µGal, reported separately.
    drop_gravity, group_gravity : Quantity
        Corrected gravity vectors for accepted drops and contributing
        groups. Use ``covariance`` with another quantity to inspect dependence.
    drop_ids, group_ids : tuple
        Identifiers in the order of the corresponding vector.
    reference_height : astropy.units.Quantity or None
        Common height in metres, if a transfer was applied.
    reference : str
        Description supplied with the uncertainty inputs.
    """

    gravity: Quantity
    statistical_error: u.Quantity
    drop_gravity: Quantity
    group_gravity: Quantity
    drop_ids: tuple
    group_ids: tuple
    reference_height: u.Quantity | None
    reference: str

    @property
    def uncertainty_budget(self) -> UncertaintyBudget:
        """First-order contributions to the occupation result in µGal."""
        return self.gravity.uncertainty


def _error(value, unit, name, *, nominal=0, scope=None, size=None):
    """Bind an input to a physical unit, requiring its nominal value to agree."""
    if value is None:
        source = _Source(name, False, scope)
        n = 1 if size is None else size
        base = nominal if size is None else np.full(size, nominal)
        value = Quantity._from(base * unit, {source: sparse.eye(n, format="csr")})
    elif not isinstance(value, Quantity):
        value = Quantity.exact(value)
    value = value.to(unit)
    if np.any(value.nominal.value != nominal):
        raise ValueError(f"{name} must have nominal value {nominal} in {unit}")
    if size is not None and value.nominal.shape != (size,):
        raise ValueError(f"Expected {size} elements for {name}")
    return value - nominal * unit if nominal else value


class _Inputs:
    """Resolve supplied vectors by observation identity, never by time."""

    def __init__(self, project, inputs, rows):
        self.scope = project._source_id
        self.positions = project._fit_positions[project.data["_drop_index"].to_numpy()]
        self.count = project._fit_count
        self.settings = inputs
        self.index = None
        if inputs.drop_ids is not None:
            keys = pd.Index(list(inputs.drop_ids), tupleize_cols=False)
            if not keys.is_unique or len(keys) != len(rows):
                raise ValueError("Expected one unique ID per GABL drop")
            self.index = keys.get_indexer(rows.id)
            if (self.index < 0).any():
                raise ValueError("Uncertainty drop IDs do not match the occupation")

    def error(self, name, unit, *, nominal=0, correction=False):
        if correction:
            term = self.settings.corrections.get(name)
        else:
            term = getattr(self.settings, name, None)
        if term is None:
            errors = _error(
                None,
                unit,
                name,
                nominal=nominal,
                scope=(self.scope, correction),
                size=self.count,
            )
            return errors[self.positions]
        result = _error(term, unit, name, nominal=nominal)
        if result.nominal.isscalar:
            return result
        if self.index is None or len(self.index) != result.nominal.size:
            raise ValueError(f"Supply drop_ids for the vector of {name} errors")
        return result[self.index]


def _trajectory_errors(project, rows, inputs):
    """Project the joint velocity and gravity fit covariance in SI units."""
    fits = [project._drops[i] for i in project.data["_drop_index"]]
    cov = np.array([fit.stats_results.cov_params()[:2, :2] for fit in fits])
    if project.height_profile is None:
        cov[~rows.accepted.to_numpy(dtype=bool)] = 0
    if not np.isfinite(cov).all():
        raise ValueError("Nonfinite trajectory fit covariance")
    # A two-column factor per drop keeps the g-v cross term through the
    # light correction and effective height. Preserve columns across splits.
    values, vectors = np.linalg.eigh(cov)
    if np.any(values[:, 0] < -16 * np.finfo(float).eps * values[:, 1]):
        raise ValueError("Invalid trajectory fit covariance")
    root = vectors * np.sqrt(np.maximum(0, values))[:, None, :]
    n = len(fits)
    columns = (2 * inputs.positions[:, None] + np.arange(2)).ravel()
    source = _Source("trajectory fits", True, inputs.scope)

    def component(i, unit):
        matrix = sparse.csr_matrix(
            (root[:, i, :].ravel(), columns, np.arange(0, 2 * n + 1, 2)),
            shape=(n, 2 * inputs.count),
        )
        return Quantity._from(np.zeros(n) * unit, {source: matrix})

    if project._fit_gradient != 0:
        raise ValueError("Scale propagation requires a zero-gradient GABL fit")
    for column, key in (("g", "g0"), ("v0", "v0"), ("drop_duration", "drop_duration")):
        if not np.array_equal(project.data[column], [fit.results[key] for fit in fits]):
            raise ValueError(f"GABL {column} differs from the fitted trajectories")

    # At fixed fringe indices and counter readings g scales as LF²,
    # v as LF and duration as 1/F. L and F denote wavelength and frequency.
    laser = inputs.error("laser_scale", u.one, nominal=1)
    clock = inputs.error("clock_scale", u.one, nominal=1)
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
        args[i] = args[i] + 1j * step * args[i].unit
        derivative = function(*args).to_value(unit).imag / step
        terms.append((error, sparse.diags(derivative, format="csr")))
    return _combine(np.zeros(len(arguments[0])) * unit, *terms)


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
    ratio = (average @ v.value) / (average @ g.value)
    # H = mean(setup) - mean(v)²/(2 mean(g)) - mean(fall distance).
    levels = project.quantity("meter_height").to_value(u.m)
    fall = free_fall_effective_measurement_height(v, t).to_value(u.m)
    expected = average @ (levels - fall) - 0.5 * ratio * (average @ v.value)
    # The sparse and pandas means accumulate terms in different orders.
    if not np.allclose(
        project._transfer.heights(project), expected[groups], rtol=0, atol=1e-12
    ):
        raise ValueError("Expected effective heights from the original fitted series")
    derivative_v = -sparse.diags(ratio) @ average
    derivative_g = sparse.diags(0.5 * ratio**2) @ average
    series = _combine(
        np.zeros(len(keys)) * u.m,
        (dv, derivative_v),
        (dg, derivative_g),
        (distance, -average),
    )
    return _combine(np.zeros(n) * u.m, (series, membership))


def _height_error(project, inputs, rows, geometry):
    """Keep one coefficient vector per profile and one error per setup."""
    settings = inputs.settings
    vertical = project.height_profile
    source = rows.h_eff.to_numpy()
    target = project.reference_height.to_value(u.m)
    setups = settings.setup_errors
    if isinstance(setups, Mapping) or setups is None:
        setups = {} if setups is None else setups
        sessions = set(project.data.seance)
        if set(setups) - sessions:
            raise ValueError("Unknown setup session")
        for session in sorted(sessions):
            offset = _error(
                setups.get(session), u.m, f"setup {session}", scope=inputs.scope
            )
            if not offset.nominal.isscalar:
                raise ValueError("Expected scalar setup errors")
            geometry = geometry + offset * (rows.seance.to_numpy() == session).astype(
                float
            )
    else:
        offset = _error(setups, u.m, "setup")
        if not offset.nominal.isscalar:
            raise ValueError("Expected a scalar setup error")
        geometry = geometry + offset

    coefficients = vertical.coefficients
    gradient = np.polynomial.Polynomial(coefficients).deriv()
    result = geometry * (-gradient(source) * u.uGal / u.m)
    if settings.target_error is not None:
        level = _error(settings.target_error, u.m, "target height")
        if not level.nominal.isscalar:
            raise ValueError("Expected a scalar target error")
        result = result + level * (gradient(target) * u.uGal / u.m)

    powers = np.arange(1, len(coefficients))
    errors = _error(
        settings.profile_errors,
        u.uGal,
        "vertical profile",
        scope=vertical._source_id,
        size=len(powers),
    )
    design = target**powers - source[:, None] ** powers
    return result + _combine(
        np.zeros(len(rows)) * u.uGal, (errors, sparse.csr_matrix(design))
    )


def _pressure_error(project, inputs):
    """Apply the pressure and coefficient derivatives in the same pressure unit."""
    pressure = project.quantity("pres").to(_PRESSURE)
    reference = normal_pressure(project.quantity("height")).to(_PRESSURE)
    coefficient = project.quantity("baro_factor").to(_FACTOR)
    return inputs.error("barometer", _PRESSURE) * coefficient + inputs.error(
        "baro_factor", _FACTOR
    ) * (pressure - reference)


def _project_estimate(project, rows, drop_errors, reference):
    """Project errors only, keeping the production order of nominal arithmetic."""
    accepted = rows.accepted.to_numpy(dtype=bool)
    active = rows.loc[accepted]
    drops = Quantity._from(active.g_result.to_numpy() * u.uGal, drop_errors._effects)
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
    groups = _combine(means.g_result.to_numpy() * u.uGal, (drops, average))
    weights = sparse.csr_matrix(active.weight.to_numpy()[None, :])
    gravity = _combine(project.gravity, (drops, weights))
    return GABLEstimate(
        gravity,
        project.occupation.final.err.item() * u.uGal,
        drops,
        groups,
        tuple(active.id),
        tuple(means.index),
        project.reference_height,
        reference,
    )


def _physical_terms(project, inputs, arguments, errors):
    """Linearize only models with known inputs and declared conventions."""
    settings = inputs.settings
    result = errors[0].to(u.uGal)
    remaining = set(project.corrections)
    provider, binding = project.corrections.get("c_dop", (None, {}))
    light = provider.func if isinstance(provider, partial) else provider
    if light is finite_speed_of_light_correction:
        meta = project.quantity("c_dop").info.meta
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
        result = result + _differentiate(model, arguments, errors, u.uGal)
        remaining.remove("c_dop")

    provider, binding = project.corrections.get("c_atm", (None, {}))
    if provider is atmospheric_pressure_correction:
        if binding != {
            "height": "height",
            "pressure": "pres",
            "barometric_factor": "baro_factor",
        }:
            raise ValueError("Cannot resolve the GABL pressure inputs")
        result = result + _pressure_error(project, inputs)
        remaining.remove("c_atm")
    elif settings.barometer is not None or settings.baro_factor is not None:
        raise ValueError("Pressure inputs require the built-in atmospheric correction")

    if settings.vacuum_pressure is not None or settings.vacuum_coefficient is not None:
        if settings.vacuum_pressure is None or settings.vacuum_coefficient is None:
            raise ValueError("Supply both vacuum inputs")
        if "c_vac" in settings.corrections or "c_vac" not in remaining:
            raise ValueError("Specify the active vacuum term only once")
        if project.corrections["c_vac"] != (_vacuum, {"x": "aero_coeff", "y": "vac"}):
            raise ValueError("Vacuum inputs require the built-in vacuum correction")
        result = result + inputs.error("vacuum_pressure", _PRESSURE) * project.quantity(
            "aero_coeff"
        ).to(_FACTOR)
        result = result + inputs.error(
            "vacuum_coefficient", _FACTOR
        ) * project.quantity("vac").to(_PRESSURE)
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

    rows = project.drop_contributions
    if rows.id.isna().any() or not rows.id.is_unique:
        raise ValueError("Expected unique GABL drop IDs")
    inputs = _Inputs(project, settings, rows)
    arguments, errors = _trajectory_errors(project, rows, inputs)
    corrected = _physical_terms(project, inputs, arguments, errors)

    # Exclude only after computing the series geometry from all trajectories.
    accepted = rows.accepted.to_numpy(dtype=bool)
    selected = corrected[accepted]
    if project.height_profile is not None:
        geometry = _geometry(project, arguments, errors)
        selected = selected + _height_error(
            project, inputs, rows.loc[accepted], geometry[accepted]
        )

    return _project_estimate(project, rows, selected, settings.reference)
