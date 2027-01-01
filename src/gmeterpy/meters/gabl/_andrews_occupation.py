"""Balanced occupations with conditional propagation through session fits."""

from dataclasses import dataclass
from math import fsum, hypot
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy import sparse
from thegeodesy import u
from thegeodesy.metrology import Quantity, propagate

from ._andrews import fit_sessions
from .calibration import assignment_table
from .uncertainty import _drop_errors, _height_datum


@dataclass(frozen=True)
class AndrewsOccupation:
    """Balanced downward gravity and two separate measures of precision.

    Attributes
    ----------
    gravity, session_gravity : thegeodesy.metrology.Quantity
        Scalar occupation and session vector in summary order, in µGal.
        They retain shared physical error sources, conditional on the
        fitted session combination weights. Missing sources stay unknown.
    statistical_error : pint.Quantity
        Standard error in µGal from independent H1 sampling variances.
    summary, drops : pandas.DataFrame
        As in `AndrewsSessions`, with dimensionless occupation weights.
        The drop weight for the occupation includes both stages of fitting.
        The signed sensitivity differentiates final gravity with respect
        to corrected drop gravity, including the fitted residual scale.
    azimuths, directions, final : pandas.DataFrame
        Downward gravity (g_result) and statistical standard error (stderr)
        in µGal. The final row includes known physical standard uncertainty
        (known_std, µGal), missing sources, height datum and target height in metres
        (absent before transfer). A partial budget is not a total uncertainty.
    ocean_loading : dict
        Ocean source and any applied height transfer.
    calibration_assignments : pandas.DataFrame
        Certificates resolved for the fitted drops.
    """

    gravity: Quantity
    session_gravity: Quantity
    statistical_error: u.Quantity
    summary: pd.DataFrame
    drops: pd.DataFrame
    azimuths: pd.DataFrame
    directions: pd.DataFrame
    final: pd.DataFrame
    ocean_loading: dict
    calibration_assignments: pd.DataFrame

    @property
    def uncertainty_budget(self):
        """Conditional first-order physical uncertainty in µGal."""
        return self.gravity.uncertainty


def _derivative(values, weights, scale):
    """Differentiate the Andrews score and the median scale jointly.

    For z = (y - location) / scale, the score differential is proportional
    to sum(c * (dy - dlocation - z * dscale)), where c is the score
    derivative. Substitute the median absolute residual differential
    before solving for dlocation. See thegeodesy.analysis.andrews_location.
    """
    # Recover centred residuals without subtracting a rounded absolute fit.
    # Match the provider's power-of-two scaling, including for an even
    # sample whose two central observations would overflow when summed.
    exponent = int(np.frexp(np.max(np.abs(values)))[1])
    scaled = np.ldexp(values, -exponent)
    scale = np.ldexp(scale, -exponent)
    mid = len(values) // 2
    centred = scaled - np.partition(scaled, mid)[mid]
    residual = centred - fsum(centred * weights) / fsum(weights)
    with np.errstate(over="ignore"):
        z = residual / scale
    c = np.zeros(len(z))
    active = weights > 0
    c[active] = np.cos(z[active] / 1.339)
    coupling = fsum(c[active] * z[active]) / NormalDist().inv_cdf(0.75)

    # An even median uses the two central ranks with equal coefficients.
    # A tie extending beyond those ranks has no unique derivative unless
    # the scale term vanishes by symmetry.
    absolute = np.abs(z)
    order = np.argsort(absolute)
    left, right = (len(z) - 1) // 2, len(z) // 2
    middle = order[left : right + 1]
    # The fit stops at 1e-12 in scale units. Allow ten such steps when
    # deciding whether a middle rank can be distinguished from a neighbour.
    if abs(coupling) > 64 * np.finfo(float).eps * len(z):
        for i in middle:
            tied = np.abs(absolute - absolute[i]) <= 1e-11
            if tied.sum() > tied[middle].sum() or absolute[i] <= 1e-11:
                raise ValueError("Unresolved median residual in Andrews propagation")
        c[middle] -= coupling * np.sign(z[middle]) / len(middle)

    denominator = fsum(c)
    if abs(denominator) <= np.sqrt(np.finfo(float).eps) * fsum(abs(c)):
        raise ValueError("Singular Andrews location derivative")
    derivative = c / denominator
    if not np.isfinite(derivative).all():
        raise ValueError("Cannot resolve Andrews sensitivity")
    return derivative


def _average(values, errors, weights):
    centre = values[0]
    with np.errstate(over="ignore"):
        offsets = values - centre
    if np.isfinite(offsets).all():
        mean = centre + fsum(weights * offsets)
    else:
        mean = fsum(weights * values)
    error = hypot(*(weights * errors))
    if not np.isfinite(mean) or not np.isfinite(error) or error <= 0:
        raise ValueError("Occupation mean or error outside numerical range")
    return dict(g_result=mean, stderr=error)


def _balance(summary):
    """Use H1 precisions within an azimuth only, preserving reversal symmetry."""
    azimuths = {}
    combination = np.zeros(len(summary))
    for name, idx in summary.groupby("azimuth", sort=True).indices.items():
        group = summary.iloc[idx]
        errors = group.stderr.to_numpy()
        if not np.isfinite(errors).all() or np.any(errors <= 0):
            raise ValueError("Expected positive finite session standard errors")
        precision = (errors.min() / errors) ** 2
        weights = precision / fsum(precision)
        combination[idx] = weights
        azimuths[name] = _average(group.g_result.to_numpy(), errors, weights)

    directions = {}
    for pair in ("ns", "we"):
        if not set(pair).intersection(azimuths):
            continue
        if not set(pair).issubset(azimuths):
            raise ValueError(f"Require both opposing azimuths in {pair}")
        a, b = (azimuths[key] for key in pair)
        directions[pair] = dict(
            g_result=a["g_result"] / 2 + b["g_result"] / 2,
            stderr=hypot(a["stderr"] / 2, b["stderr"] / 2),
        )
    if not directions:
        raise ValueError("Expected a complete opposing pair")
    combination /= 2 * len(directions)
    if np.any(combination == 0):
        raise ValueError("Session weight outside numerical range")
    summary["occupation_weight"] = combination
    final = _average(
        summary.g_result.to_numpy(), summary.stderr.to_numpy(), combination
    )
    return (
        pd.DataFrame(azimuths).T.rename_axis("azimuth"),
        pd.DataFrame(directions).T.rename_axis("direction"),
        final,
    )


def _propagate(project, settings, summary, drops, gradient):
    nominal = summary.g_result.to_numpy() * u.uGal
    if not project._drops:
        if settings is not None:
            raise ValueError("Calibration inputs require fitted trajectories")
        return Quantity(
            nominal, name="unavailable drop uncertainties"
        ), assignment_table(())

    rows = project.drop_results
    accepted = drops.weight.to_numpy() > 0
    rows["accepted"] = accepted
    errors, inputs = _drop_errors(project, settings, rows)
    positions = summary.index.get_indexer(drops.seance[accepted])
    matrix = sparse.csr_matrix(
        (gradient[accepted], (positions, np.arange(len(positions)))),
        shape=(len(summary), len(positions)),
    )
    return propagate(nominal, (errors, matrix)), assignment_table(inputs.assignments)


def combine_sessions(project, inputs):
    """Assemble detached tables and preserve common sources across all groups."""
    datum = _height_datum(project)
    summary, drops, source = fit_sessions(project, occupation=True)
    azimuths, directions, final = _balance(summary)
    gradient = np.zeros(len(drops))
    for name, idx in drops.groupby("seance", observed=True, sort=False).indices.items():
        used = idx[drops.used.to_numpy()[idx]]
        group = drops.iloc[used]
        gradient[used] = _derivative(
            group.g_result.to_numpy(),
            group.weight.to_numpy(),
            summary.at[name, "scale"],
        )
    weights = summary.occupation_weight.to_numpy()
    factors = weights[summary.index.get_indexer(drops.seance)]
    drops["occupation_weight"] = factors * drops.normalised_weight
    drops["sensitivity"] = factors * gradient
    sessions, assignments = _propagate(project, inputs, summary, drops, gradient)
    gravity = propagate(
        final["g_result"] * u.uGal, (sessions, sparse.csr_matrix(weights[None, :]))
    )
    budget = gravity.uncertainty
    height = project.reference_height
    final.update(
        known_std=float(budget.known_std.m_as(u.uGal)) if project._drops else np.nan,
        missing=", ".join(budget.missing),
        height_datum=datum,
        reference_height_m=None if height is None else float(height.m_as(u.m)),
    )
    return AndrewsOccupation(
        gravity,
        sessions,
        final["stderr"] * u.uGal,
        summary,
        drops,
        azimuths,
        directions,
        pd.DataFrame([final]),
        source,
        assignments,
    )
