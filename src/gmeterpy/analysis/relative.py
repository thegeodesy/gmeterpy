"""Adjustment of one reviewed relative traverse."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import sparse
from thegeodesy import u
from thegeodesy.metrology import Quantity, magnitude_in, propagate

from gmeterpy.models import VerticalGravityProfile
from gmeterpy.survey import RelativeObservations

from .loop_differences import _closures, _ties

if TYPE_CHECKING:
    from gmeterpy.meters.scintrex import CalibratedTraverse


# Network recipes hash the binary64 indications and their signed responses.
# Preserve the original conversion through SI. Computing the ratio of the
# two SI factors rounds differently from a direct change of metric prefix.
_SI = u.m / u.s**2
_MGAL_TO_UGAL = ((1 * u.mGal).m_as(_SI) / (1 * u.uGal).m_as(_SI)) * (u.uGal / u.mGal)


def _indications_ugal(gravity):
    """Scale raw indications and their signed responses identically for all fits."""
    return gravity.to(u.mGal) * _MGAL_TO_UGAL


class LoopRankError(ValueError):
    """The requested point levels and drift are not separately estimable."""

    def __init__(self, rank, columns):
        self.rank = rank
        self.columns = columns
        super().__init__(
            f"Loop rank {rank} of {columns}. Repeat a point at a different time "
            "to separate drift from station gravity."
        )


@dataclass(frozen=True, slots=True, eq=False)
class LoopAdjustment:
    """Fit of one meter zero and relative point gravities, with optional drift.

    Use ``fit_relative_loop``. The result is conditional on the selection,
    weights, time scale, additive corrections and any height transfer.
    No absolute gravity is inferred.

    Attributes
    ----------
    observations : RelativeObservations
        Full survey with exclusions and station layout.
    points : tuple of str
        Point labels in order of first retained acquisition.
    reference : str
        Point set to zero in the local gravity datum.
    indications : Quantity
        Gravity plus the meter zero at the original time origin, in
        µGal in point order. These intercepts are independent of the
        choice of reference.
    drift_rate : Quantity or None
        Additive drift of the indications in µGal/h for the linear model.
    values : Quantity
        Accepted indications after any transfer, in µGal in table order.
    weighting : str
        Either 'uncertainty' or 'equal'.
    rank, dof : int
        Design rank and residual degrees of freedom.
    chi_square : float or None
        Sum of squared residuals divided by their respective input
        variances for uncertainty weights. None with equal weighting or
        externally calibrated readings with shared effects.
    height_datum : str or None
        Common description of the local vertical origin at each point.
    """

    observations: RelativeObservations = field(repr=False)
    points: tuple[str, ...]
    reference: str
    indications: Quantity
    drift_rate: Quantity | None
    values: Quantity = field(repr=False)
    weighting: str
    rank: int
    dof: int
    chi_square: float | None
    height_datum: str | None
    _table: pd.DataFrame = field(repr=False)
    _profiles: tuple = field(repr=False)
    calibrated: CalibratedTraverse | None = field(default=None, repr=False)

    @property
    def table(self):
        """Detached active rows in acquisition order with observed minus fitted residuals."""
        return self._table.copy()

    @property
    def zero(self):
        """Meter zero at the origin in µGal under the chosen local datum."""
        return self.indications[self.points.index(self.reference)]

    @property
    def gravity(self):
        """Relative point gravities in µGal, including exact zero at the reference."""
        return self.indications - self.zero

    def ties(self, pairs=None):
        """Form end minus start differences at the fitted reporting levels.

        Parameters
        ----------
        pairs : iterable of (str, str), optional
            Ordered (start, end) point names. The default connects
            consecutive points in order of first accepted appearance.

        Returns
        -------
        LoopTies
            Adjusted differences with full joint covariance, including
            shared endpoints and any drift fitted to the same readings.

        Raises
        ------
        KeyError, ValueError
            For unknown points, a self tie, duplicate directed pairs or
            an empty choice. Both orientations may be requested together.
        """
        return _ties(self, pairs)

    def closures(self):
        """Check later visits against the first retained setup at each point.

        Returns
        -------
        LoopClosures
            Signed returns from weighted means, their changes after
            drift removal and independent closure contrasts in µGal.
            A single nonzero return interval cannot check a free linear
            rate independently using the setup means alone.
        """
        return _closures(self)

    @property
    def residuals(self):
        """Observed minus fitted in µGal, with the full fit dependence.

        The returned vector is in table order. Materializing its source
        sensitivities can require quadratic storage in the number of rows.
        Use ``table.residual_ugal`` for the nominal values alone.
        """
        indices = [self.points.index(point) for point in self._table.point]
        predicted = self.indications[indices]
        if self.drift_rate is not None:
            predicted = predicted + self.drift_rate * (
                self._table.elapsed_h.to_numpy() * u.h
            )
        errors = self.values - predicted
        # Use the centred solution for the nominal values as in the table.
        return errors.with_nominal(self._table.residual_ugal.to_numpy() * u.uGal)

    def covariance(self):
        """Return the full parameter covariance at the adopted variance scale.

        Returns
        -------
        numpy.ndarray
            Square matrix in point order for the indication intercepts
            (µGal), followed by the rate (µGal/h) when fitted. Each entry
            uses the product of the corresponding parameter units.

        Raises
        ------
        ValueError
            If a contributing source has unknown uncertainty.
        """
        block = self.indications.covariance(self.indications).magnitude
        rate = self.drift_rate
        if rate is None:
            return block
        cross = self.indications.covariance(rate).magnitude[:, None]
        return np.block([[block, cross], [cross.T, rate.covariance(rate).magnitude]])


def _metres(value):
    if (
        not isinstance(value, u.Quantity)
        or value.ndim != 0
        or not np.isfinite(value.magnitude)
    ):
        raise ValueError("Supply finite scalar heights with length units")
    return float(magnitude_in(value, u.m))


def _transfer(table, heights, datum, profiles, height, active):
    """Transfer fixed geometry without modifying any acquired indication."""
    table["transfer_ugal"] = 0.0
    if heights is None:
        if any(v is not None for v in (datum, profiles, height)):
            raise ValueError("Supply sensor heights for the declared geometry")
        return ()
    if not isinstance(datum, str) or not datum.strip():
        raise ValueError("Specify a local height datum")
    if (profiles is None) != (height is None):
        raise ValueError("Supply both profiles and a reporting height")
    if "c_height" in active:
        raise ValueError("Height correction already active, verify the reporting level")
    if not set(table.setup).issubset(heights):
        raise ValueError("Missing a sensor height for an accepted setup")
    table["sensor_m"] = [_metres(heights[key]) for key in table.setup]
    if profiles is None:
        if (table.groupby("point").sensor_m.nunique() > 1).any():
            raise ValueError("Unequal sensor heights at a point require a profile")
        table["height_m"] = table.sensor_m
        return ()

    target = _metres(height)
    table["height_m"] = target
    used = []
    for name, rows in table.groupby("point", sort=False):
        profile = profiles.get(name)
        if (
            not isinstance(profile, VerticalGravityProfile)
            or profile.station != name
            or profile.height_datum != datum
        ):
            raise ValueError(f"Check profile station and height datum for {name}")
        bounds = profile.height_range
        if bounds is None or not (
            bounds[0] <= target <= bounds[1] and rows.sensor_m.between(*bounds).all()
        ):
            raise ValueError(f"Profile does not cover the requested heights at {name}")
        table.loc[rows.index, "transfer_ugal"] = profile.difference(
            rows.sensor_m.to_numpy(), target
        )
        used.append(profile)
    return tuple(used)


def _solve(y, design, precision):
    """Scale columns before the SVD and centre the large meter indication."""
    weighted = design * precision[:, None]
    scales = np.linalg.norm(weighted, axis=0)
    scales[scales == 0] = 1.0
    left, singular, right = np.linalg.svd(weighted / scales, full_matrices=False)
    threshold = max(design.shape) * np.finfo(float).eps * singular[0]
    rank = int(np.count_nonzero(singular > threshold))
    if rank != design.shape[1]:
        raise LoopRankError(rank, design.shape[1])
    gain = ((right.T / singular) @ left.T) * precision / scales[:, None]
    centered = y - y[0]
    beta = gain @ centered
    prediction = design @ beta
    residual = centered - prediction
    leverage = np.sum(left**2, axis=1)
    return gain, beta, prediction + y[0], residual, leverage


def fit_relative_loop(
    observations,
    *,
    drift,
    weighting="uncertainty",
    reference=None,
    heights=None,
    height_datum=None,
    profiles=None,
    height=None,
):
    r"""Estimate point differences and optional linear drift from individual readings.

    Fit one continuous meter state. The prediction in µGal is a point
    intercept plus a common rate times hours since the original loop
    origin. Each intercept equals point gravity plus one instrument zero.
    Fix the reference point to zero to separate the two. Files and returns
    never introduce extra meter zeros.

    Parameters
    ----------
    observations : RelativeObservations
        One assigned traverse with one consistent correction basis.
        All retained readings at a point must refer to comparable heights.
    drift : {'linear', 'none'}
        Estimate a signed rate from pre-drift readings, or fit only point
        intercepts. Remove header drift at import before fitting a rate.
    weighting : {'uncertainty', 'equal'}, optional
        Default uses inverse variances of independent reading errors.
        Equal weights allow unknown uncertainties. Neither option estimates
        or rescales the supplied uncertainties from the residuals.
    reference : str, optional
        Local gravity datum. Defaults to the first accepted point.
    heights : mapping of int to pint.Quantity, optional
        Fixed sensor height per setup, positive up. Omitting heights
        assumes one common level per point without assigning a value.
    height_datum : str, optional
        Local origin for the supplied heights. Required with heights.
    profiles : mapping of str to VerticalGravityProfile, optional
        Fixed external profiles by point. Required to combine unequal
        levels at one point. Extrapolation is disallowed.
    height : pint.Quantity, optional
        Reporting height above each local origin. With profiles, add
        profile(target) minus profile(sensor) before the fit.

    Returns
    -------
    LoopAdjustment
        Fitted intercepts, local gravities, rate, covariance and diagnostics
        for the retained rows. Gravity is positive down. Time differences
        use the UTC clock labels without leap-second adjustments.

    Raises
    ------
    LoopRankError
        If the scaled design lacks full column rank.
    ValueError
        For invalid selections, weights, correction states or geometry.

    Notes
    -----
    The calculation assumes stable point gravities, a continuous
    instrument and fixed input corrections. Review height, time, tidal
    convention and any resets before using this single-loop model.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from gmeterpy.meters.scintrex import ScintrexCG5
    >>> from thegeodesy import u
    >>> header = "/ Drift: 0\n/ DriftTime Start: 00:00:00\n/ DriftDate Start: 2020-01-01\n/ Tide Correction: NO\n"
    >>> rows = "".join(f"1 {p} 0 {g} .001 0 0 0 0 60 0 0{i}:00:00 0 0 2020-01-01\n"
    ...                for i, (p,g) in enumerate([("A",10),("B",10.011),("A",10.002)]))
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "test.txt"
    ...     _ = path.write_text(header+rows)
    ...     raw = ScintrexCG5(path,use_drift=False).native
    >>> loop = raw.observations(loop="day",serial="01",utc_offset=0*u.h,uncertainty=1*u.uGal)
    >>> fit = fit_relative_loop(loop.assign(reason="Verified codes"),drift="linear")
    >>> fit.gravity.nominal.magnitude.round(5).tolist()
    [0.0, 10.0]
    """
    if (
        not isinstance(observations, RelativeObservations)
        or not observations.assignments
    ):
        raise ValueError("Confirm station assignments before fitting a loop")
    if drift not in ("linear", "none") or weighting not in ("uncertainty", "equal"):
        raise ValueError("Invalid drift or weighting model")
    if drift == "linear" and "c_drift" in observations.active_corrections:
        raise ValueError("Import with use_drift=False before estimating drift")

    table = observations.table
    selected = table.loc[table.accepted].sort_values("number")
    if selected.empty:
        raise ValueError("No accepted readings")
    points = tuple(selected.point.unique())
    if reference is None:
        reference = points[0]
    if reference not in points:
        raise ValueError("Reference needs an accepted reading")
    gravity = _indications_ugal(observations.gravity[selected.index.to_numpy()])
    data = selected[["id", "number", "utc", "point", "setup", "sample"]].reset_index(
        drop=True
    )
    used = _transfer(
        data, heights, height_datum, profiles, height, observations.active_corrections
    )
    values = gravity + data.transfer_ugal.to_numpy() * u.uGal

    return _fit_indications(
        observations,
        data,
        values,
        values,
        points,
        reference,
        drift,
        weighting,
        height_datum,
        used,
    )


def _fit_indications(
    observations,
    data,
    values,
    noise,
    points,
    reference,
    drift,
    weighting,
    height_datum,
    used,
    calibrated=None,
):
    """Keep independent reading weights separate from propagated shared effects."""
    elapsed = (data.utc - observations.origin).dt.total_seconds().to_numpy() / 3600
    data["elapsed_h"] = elapsed
    design = (data.point.to_numpy()[:, None] == np.array(points)).astype(float)
    if drift == "linear":
        design = np.column_stack((design, elapsed))
    precision = np.ones(len(data))
    if weighting == "uncertainty":
        budget = noise.uncertainty
        if budget.missing or np.any(budget.std.m_as(u.uGal) <= 0):
            raise ValueError(
                "Supply positive standard uncertainties or request equal weights"
            )
        precision = 1 / budget.std.m_as(u.uGal)

    values = values.to(u.uGal)
    observed = values.nominal.m_as(u.uGal)
    gain, beta, predicted, residual, leverage = _solve(observed, design, precision)
    levels = beta[: len(points)] + observed[0]

    indications = propagate(
        levels * u.uGal, (values, sparse.csr_matrix(gain[: len(points)]))
    )
    rate = None
    if drift == "linear":
        rate = propagate(
            beta[-1] * u.uGal / u.h, (values, sparse.csr_matrix(gain[-1:]))
        )

    data["weight"] = precision**2
    data["observed_ugal"] = observed
    data["fitted_ugal"] = predicted
    data["residual_ugal"] = residual
    data["leverage"] = leverage
    cost = (
        float(np.sum((precision * residual) ** 2))
        if weighting == "uncertainty" and calibrated is None
        else None
    )
    rank = design.shape[1]
    return LoopAdjustment(
        observations,
        points,
        reference,
        indications,
        rate,
        values,
        weighting,
        rank,
        len(data) - rank,
        cost,
        height_datum,
        data,
        used,
        calibrated,
    )
