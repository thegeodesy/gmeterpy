"""Vertical differences in downward gravity at upward heights."""

from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
import pandas as pd
from thegeodesy import analysis, u
from thegeodesy.metrology import Quantity, propagate

from gmeterpy.models import VerticalGravityProfile
from gmeterpy.survey import RelativeTraverse
from gmeterpy.survey.relative import _label

from ._linear import transform
from .robust import _fit_huber


def _height(value):
    if isinstance(value, u.Quantity):
        value = Quantity.exact(value)
    if not isinstance(value, Quantity) or value.nominal.ndim != 0:
        raise ValueError("Supply a scalar height with length units")
    return value.to(u.m)


def _difference(profile, coefficients, source, target, extrapolate=False):
    lo, hi = profile.height_range or (np.inf, -np.inf)
    x, y = _height(source), _height(target)
    if not extrapolate and any(not lo <= v.nominal.magnitude <= hi for v in (x, y)):
        raise ValueError(f"Outside measured height range at {profile.station}")
    x, y = x / u.m, y / u.m
    # Horner evaluation of the polynomial without its arbitrary offset.
    a = b = coefficients[-1]
    for i in reversed(range(coefficients.nominal.size - 1)):
        a, b = a * x + coefficients[i], b * y + coefficients[i]
    return b * y - a * x


@dataclass(frozen=True, slots=True, eq=False)
class VerticalSurveyFit:
    """Fitted shape of a local vertical profile from directed differences.

    ``amplitudes`` contains the coefficients of (h / 1 m) to increasing
    powers starting at one, jointly in µGal. ``profile`` gives the nominal
    polynomial. ``residuals`` are observed minus fitted in input order.
    ``level_std`` is the estimated level scatter or None for known errors.
    ``huber`` holds the group diagnostics for Huber fits, otherwise None.
    With Huber loss ``dof`` describes only the geometry and the propagated
    uncertainty is local to the fitted profile.
    """

    profile: VerticalGravityProfile
    amplitudes: Quantity
    residuals: Quantity
    dof: int
    level_std: u.Quantity | None
    _table: pd.DataFrame = field(repr=False)
    huber: analysis.HuberAdjustment | None = field(default=None, repr=False)

    def gradient(self, height, *, allow_extrapolation=False):
        """Predict the local gradient with shared coefficient effects.

        Parameters
        ----------
        height : pint.Quantity or thegeodesy.metrology.Quantity
            Scalar upward length above the profile datum.
        allow_extrapolation : bool, optional
            Permit heights outside survey coverage, default False.

        Returns
        -------
        thegeodesy.metrology.Quantity
            First derivative in µGal/m with first-order uncertainty.

        Raises
        ------
        ValueError
            For invalid heights or extrapolation without permission.
        """
        h = _height(height)
        if not isinstance(allow_extrapolation, bool):
            raise ValueError("Expected a Boolean extrapolation choice")
        lo, hi = self.profile.height_range
        if not allow_extrapolation and not lo <= h.nominal.magnitude <= hi:
            raise ValueError("Outside measured height range")
        return self.amplitudes[0] / u.m + self.curvature() * h

    def _interval(self, lower, upper, allow_extrapolation):
        lo, hi = self.profile.height_range
        a = _height(lo * u.m if lower is None else lower)
        b = _height(hi * u.m if upper is None else upper)
        x, y = a.nominal.magnitude, b.nominal.magnitude
        if not isinstance(allow_extrapolation, bool):
            raise ValueError("Expected a Boolean extrapolation choice")
        if not np.isfinite([x, y]).all() or x >= y:
            raise ValueError("Expected increasing finite heights")
        if not allow_extrapolation and (x < lo or y > hi):
            raise ValueError("Outside measured height range")
        return a, b

    def mean_gradient(self, source, target, *, allow_extrapolation=False):
        """Estimate the mean vertical gradient between two levels.

        Parameters
        ----------
        source, target : pint.Quantity or thegeodesy.metrology.Quantity
            Distinct scalar upward lengths above the same mark, either order.
        allow_extrapolation : bool, optional
            Permit endpoints outside measured coverage, default False.

        Returns
        -------
        thegeodesy.metrology.Quantity
            Mean gradient in µGal/m including shared height and fit effects.
            For linear and quadratic gravity the derivative at the midpoint
            equals the signed gravity change divided by the height change.

        Raises
        ------
        ValueError
            For invalid, coincident or uncovered heights.
        """
        x, y = _height(source), _height(target)
        if x.nominal.magnitude > y.nominal.magnitude:
            x, y = y, x
        self._interval(x, y, allow_extrapolation)
        return self.gradient((x + y) / 2, allow_extrapolation=allow_extrapolation)

    def gradient_range(self, lower=None, upper=None, *, allow_extrapolation=False):
        """Estimate the two extreme gradients over a height interval.

        Parameters
        ----------
        lower, upper : pint.Quantity or thegeodesy.metrology.Quantity, optional
            Increasing scalar upward lengths. Defaults to measured limits.
        allow_extrapolation : bool, optional
            Permit limits outside coverage, default False.

        Returns
        -------
        tuple of thegeodesy.metrology.Quantity
            Endpoint gradients in µGal/m sorted by nominal value. Their
            uncertainties refer to the respective endpoints and do not
            account for a possible change of order.

        Raises
        ------
        ValueError
            For invalid, unordered or uncovered limits.
        """
        ends = self._interval(lower, upper, allow_extrapolation)
        values = [
            self.gradient(h, allow_extrapolation=allow_extrapolation) for h in ends
        ]
        return tuple(sorted(values, key=lambda g: g.nominal.magnitude))

    def max_secant_departure(
        self, lower=None, upper=None, *, allow_extrapolation=False
    ):
        """Find the largest absolute departure from a constant mean gradient.

        Parameters
        ----------
        lower, upper : pint.Quantity or thegeodesy.metrology.Quantity, optional
            Increasing upward lengths. Defaults to the measured interval.
        allow_extrapolation : bool, optional
            Permit limits outside coverage, default False.

        Returns
        -------
        departure, height : tuple of thegeodesy.metrology.Quantity
            Signed profile minus chord in µGal and midpoint in metres.
            Uncertainty applies to the signed departure. A linear profile
            coincides with its chord throughout the interval.

        Raises
        ------
        ValueError
            For invalid, unordered or uncovered limits.

        Notes
        -----
        For a quadratic with coefficient c, the departure at height h is
        c (h - lower) (h - upper). Its magnitude peaks at the midpoint.
        """
        x, y = self._interval(lower, upper, allow_extrapolation)
        span = y - x
        departure = -self.curvature() * span * span / 8
        return departure, (x + y) / 2

    def max_transfer_uncertainty(
        self, lower=None, upper=None, *, destination=None, allow_extrapolation=False
    ):
        """Find the largest fitted standard uncertainty of a gravity transfer.

        Parameters
        ----------
        lower, upper : pint.Quantity, optional
            Increasing exact upward lengths bounding the source height.
            Defaults to measured coverage.
        destination : pint.Quantity, optional
            Exact target length above the same datum. If omitted, both
            heights vary over the interval and the lower is returned first.
        allow_extrapolation : bool, optional
            Permit heights outside measured coverage, default False.
            Extrapolation adds no model uncertainty.

        Returns
        -------
        uncertainty, source, target : tuple of pint.Quantity
            Maximum standard uncertainty in µGal and heights in metres.
            Only coefficient uncertainty contributes at these exact heights.

        Raises
        ------
        ValueError
            For invalid, uncertain, unordered or uncovered heights.

        Notes
        -----
        In metres the variance is (x-y)² times the variance of
        a₁ + (x+y) a₂. At a fixed sum of heights the greatest separation
        touches an interval boundary. Thus two fixed-target searches
        suffice. For fixed y and t = x-y, write the variance as
        t² (A + 2 B t + C t²). Check the endpoints and real roots of
        A + 3 B t + 2 C t². The zero separation is a minimum.
        """
        if any(isinstance(h, Quantity) for h in (lower, upper, destination)):
            raise ValueError("Use exact heights with length units")
        x, y = self._interval(lower, upper, allow_extrapolation)
        low, high = float(x.nominal.magnitude), float(y.nominal.magnitude)
        if destination is None:
            targets = (high, low)
        else:
            target = float(_height(destination).nominal.magnitude)
            if not np.isfinite(target):
                raise ValueError("Expected a finite destination")
            lo, hi = self.profile.height_range
            if not allow_extrapolation and not lo <= target <= hi:
                raise ValueError("Outside measured height range")
            targets = (target,)

        covariance = self.amplitudes.covariance(self.amplitudes).magnitude
        candidates = []
        for target in targets:
            sources = [low, high]
            if covariance.shape == (2, 2):
                gradient = np.array([1.0, 2 * target])
                a = gradient @ covariance @ gradient
                b = gradient @ covariance[:, 1]
                c = covariance[1, 1]
                for root in np.polynomial.polynomial.polyroots([a, 3 * b, 2 * c]):
                    source = target + root.real
                    if root.imag == 0 and low < source < high:
                        sources.append(float(source))
            for source in sources:
                change = self.difference(
                    source * u.m, target * u.m, allow_extrapolation=allow_extrapolation
                )
                candidates.append((change.uncertainty.std, source, target))
        std, source, target = max(candidates, key=lambda row: row[0].magnitude)
        if destination is None and source > target:
            source, target = target, source
        return std, source * u.m, target * u.m

    def curvature(self):
        """Return the constant second derivative of the fitted profile.

        Returns
        -------
        thegeodesy.metrology.Quantity
            Curvature in µGal/m² with fitted uncertainty. A linear fit
            constrains the curvature to zero.
        """
        if self.amplitudes.nominal.size == 1:
            return Quantity.exact(0.0 * u.uGal / u.m**2)
        return 2 * self.amplitudes[1] / u.m**2

    @property
    def diagnostics(self):
        """Directed observations with predictions and residual uncertainties.

        Returns
        -------
        pandas.DataFrame
            Rows in input order. Observed minus fitted residuals and their
            standard uncertainties are in µGal. Standardised residuals
            are dimensionless and undefined for zero uncertainty.
        """
        table = self.table
        table["prediction_ugal"] = table.delta_g.astype(float) - table.residual_ugal
        std = self.residuals.uncertainty.std.m_as(u.uGal)
        table["residual_std_ugal"] = std
        table["standardised"] = table.residual_ugal / table.residual_std_ugal.where(
            std > 0
        )
        return table

    @property
    def set_diagnostics(self):
        """Summarise observed minus fitted differences by measurement set.

        Returns
        -------
        pandas.DataFrame
            Number of ties, RMS and largest absolute residual in µGal.
            These descriptive statistics give each retained tie equal weight.
        """
        return self._table.groupby(
            self._table.runn, sort=False, observed=True
        ).residual_ugal.agg(
            count="size",
            rms_ugal=lambda r: np.sqrt(np.mean(r**2)),
            max_abs_ugal=lambda r: r.abs().max(),
        )

    @property
    def table(self):
        """Original directed ties and residuals in µGal, keyed by source index."""
        return self._table.copy()

    def difference(self, source, target, *, allow_extrapolation=False):
        """Predict gravity at target minus gravity at source.

        Parameters
        ----------
        source, target : pint.Quantity or thegeodesy.metrology.Quantity
            Scalar heights above the profile origin, positive upward.
            Ordinary lengths are exact. Reuse shared sources explicitly.
        allow_extrapolation : bool, optional
            By default require both nominal heights inside survey coverage.
            Enabling extrapolation adds no model uncertainty.

        Returns
        -------
        thegeodesy.metrology.Quantity
            Signed change in µGal with first-order height and fit effects.

        Raises
        ------
        ValueError
            For invalid or uncovered heights.
        """
        if not isinstance(allow_extrapolation, bool):
            raise ValueError("Expected a Boolean extrapolation choice")
        return _difference(
            self.profile, self.amplitudes, source, target, allow_extrapolation
        )


def _covariance(block, keys):
    if not isinstance(block, pd.DataFrame) or not all(
        axis.is_unique and set(axis) == set(keys)
        for axis in (block.index, block.columns)
    ):
        raise ValueError("Check both covariance axes against observation keys")
    return block.reindex(index=keys, columns=keys).to_numpy(dtype=float)


def _valid_tie_ids(index):
    """Require a unique ID with no missing component on every input tie."""
    if not index.is_unique:
        return False
    if isinstance(index, pd.MultiIndex):
        # Pandas encodes a missing label as -1 in the corresponding level.
        return all(-1 not in codes for codes in index.codes)
    return not index.hasnans


def _vertical_inputs(
    ties,
    *,
    station,
    height_datum,
    degree,
    level_covariance=None,
    tie_covariance=None,
    huber=None,
):
    """Build the same labelled design and covariance for validation and fitting."""
    station = _label(station, "station")
    height_datum = _label(height_datum, "height datum")
    if (
        not isinstance(degree, Integral)
        or isinstance(degree, bool)
        or degree not in (1, 2)
    ):
        raise ValueError("Use degree 1 or 2")
    cols = ["runn", "level_1", "level_2", "delta_g"]
    if (
        not isinstance(ties, pd.DataFrame)
        or ties.empty
        or not _valid_tie_ids(ties.index)
        or not ties.columns.is_unique
        or not set(cols) <= set(ties)
        or ties[cols].isna().any().any()
        or ("station" in ties and not ties.station.eq(station).fillna(False).all())
    ):
        raise ValueError("Check tie IDs, runs, station and required columns")
    if level_covariance is not None and tie_covariance is not None:
        raise ValueError("Specify only one covariance")
    estimate = level_covariance is None and tie_covariance is None
    if huber is not None and estimate:
        raise ValueError("Huber profile fitting requires a supplied covariance")
    edges = ties[["level_1", "level_2"]].to_numpy(float)
    if not np.isfinite(edges).all() or np.any(edges[:, 0] == edges[:, 1]):
        raise ValueError("Expected distinct finite heights")
    keys = list(
        dict.fromkeys(
            (run, h) for run, pair in zip(ties.runn, edges, strict=True) for h in pair
        )
    )
    positions = {k: i for i, k in enumerate(keys)}
    incidence = np.zeros((len(ties), len(keys)))
    for row, (run, (start, end)) in enumerate(zip(ties.runn, edges, strict=True)):
        incidence[row, positions[run, start]] = -1
        incidence[row, positions[run, end]] = 1
    h = np.array([k[1] for k in keys]) / 1000
    design = incidence @ np.vander(h, degree + 1, increasing=True)[:, 1:]
    y = ties.delta_g.to_numpy(float)
    if tie_covariance is not None:
        cov = _covariance(tie_covariance, ties.index)
    else:
        levels = (
            np.eye(len(keys))
            if level_covariance is None
            else _covariance(level_covariance, keys)
        )
        Quantity(np.zeros(len(keys)), covariance=levels)
        cov = incidence @ levels @ incidence.T
    return station, height_datum, estimate, h, design, y, cov


def fit_vertical_survey(
    ties,
    *,
    station,
    height_datum,
    degree=2,
    level_covariance=None,
    tie_covariance=None,
    huber=None,
):
    """Fit gravity changes with a common profile across measurement runs.

    Parameters
    ----------
    ties : pandas.DataFrame
        Unique tie index, run identifier ``runn``, fixed upward heights
        ``level_1`` and ``level_2`` in mm and second minus first ``delta_g``
        in µGal. Repeated (run, mm) pairs identify the same level.
    station, height_datum : str
        Physical mark and common local origin. A station column, if
        present, must match the supplied station.
    degree : int, optional
        Polynomial degree, one or two (default).
    level_covariance, tie_covariance : pandas.DataFrame, optional
        Known covariance in µGal² indexed on both axes by (run, mm)
        or by tie ID respectively. Supply at most one. With neither,
        estimate a common independent level variance from the residuals.
        No other columns are interpreted as weights.
    huber : Huber, optional
        Use Huber loss with a supplied covariance. Give ties sharing a
        noisy level the same group, for example ``groups="run"`` when
        runs are independent. Omit for least squares.

    Returns
    -------
    VerticalSurveyFit
        Nominal profile, uncertain shape, tie residuals and degrees of freedom.

    Raises
    ------
    ValueError
        For inconsistent labels, invalid geometry, singular tie covariance,
        deficient design, undefined local sensitivity or missing
        redundancy for variance estimation.
    thegeodesy.analysis.ConvergenceError
        If the Huber weights fail to stabilise.

    Notes
    -----
    With end-minus-start incidence D and polynomial basis B, the mean is
    D B a and level errors give covariance D C Dᵀ. For unknown level
    variance use C = I, then scale by the weighted residual sum of squares
    divided by residual degrees of freedom. Known covariance stays fixed.

    Examples
    --------
    >>> import pandas as pd
    >>> from thegeodesy import u
    >>> from gmeterpy.analysis import fit_vertical_survey
    >>> data = pd.DataFrame(dict(runn=[1,2],level_1=[0,0],level_2=[1000,1000],
    ...                          delta_g=[-301.,-299.]))
    >>> fit = fit_vertical_survey(data,station="A",height_datum="mark",degree=1)
    >>> round(float(fit.difference(0*u.m,50*u.cm).nominal.magnitude), 6)
    -150.0
    """
    station, height_datum, estimate, h, design, y, cov = _vertical_inputs(
        ties,
        station=station,
        height_datum=height_datum,
        degree=degree,
        level_covariance=level_covariance,
        tie_covariance=tie_covariance,
        huber=huber,
    )
    values = Quantity(y * u.uGal, covariance=cov, name="vertical ties")
    data = ties.copy()
    if huber is None:
        adjustment = analysis.adjust_linear(design, y, cov)
        gain = adjustment.gain
        dof = adjustment.degrees_of_freedom
    else:
        adjustment = _fit_huber(huber, design, y, cov, data, vertical=True)
        gain = adjustment.sensitivity().gain
        dof = len(design) - degree

    scatter = None
    if estimate:
        if dof <= 0:
            raise ValueError("Need redundant ties to estimate level scatter")
        variance = adjustment.chi_square / dof
        scatter = np.sqrt(variance) * u.uGal
        values = Quantity(
            y * u.uGal, covariance=cov * variance, name="estimated level scatter"
        )
    data["residual_ugal"] = adjustment.residuals
    shape = propagate(adjustment.parameters * u.uGal, (values, gain))
    profile = VerticalGravityProfile(
        (0.0, *shape.nominal.magnitude),
        station=station,
        height_datum=height_datum,
        height_range=(h.min(), h.max()),
    )
    return VerticalSurveyFit(
        profile,
        shape,
        values - transform(design, shape),
        dof,
        scatter,
        data,
        adjustment if huber is not None else None,
    )


@dataclass(frozen=True, slots=True, eq=False)
class LevelledTraverse:
    """Sensor heights and signed transfers in the original traverse row order.

    ``correction`` is target minus sensor gravity in µGal, including
    excluded rows. ``height`` is the reporting level in metres.
    """

    traverse: RelativeTraverse
    heights: Quantity
    height: Quantity
    height_datum: str
    correction: Quantity
    profiles: tuple

    @property
    def table(self):
        """Detached observations with upward heights in m and signed transfer in µGal."""
        return self.traverse.readings.table.assign(
            sensor_m=self.heights.nominal.magnitude,
            height_m=self.height.nominal.magnitude,
            transfer_ugal=self.correction.nominal.magnitude,
        )

    def locate(self, marks):
        """Locate the sensor and reporting point at each reading epoch.

        Parameters
        ----------
        marks : mapping of str to gmeterpy.survey.SurveyMark
            Explicit correspondence from each assigned point label to a
            distinct physical mark. Use one frame and ellipsoid, with both
            heights along the normal from the declared datum.

        Returns
        -------
        tuple of gmeterpy.survey.ReadingLocation
            One pair per reading in table order, including rejected rows.
            Each installation is identified by model, serial, loop and setup
            number. The signed gravity transfer is unchanged.

        Raises
        ------
        ValueError
            For missing or inconsistent marks or a setup spanning a break
            in station coverage.
        """
        from gmeterpy.survey.marks import ReadingLocation, _survey_marks, _utc

        rows = self.traverse.readings
        table = rows.table
        selected = _survey_marks(marks, table.point.unique(), self.height_datum)
        for _, group in table.groupby("setup"):
            mark = selected[group.point.iloc[0]]
            mark._covering(_utc(group.utc.min()), _utc(group.utc.max()))

        accepted = set(rows.accepted)
        locations = []
        for i, row in enumerate(table.itertuples()):
            mark = selected[row.point]
            epoch = _utc(row.utc)
            sensor = mark.locate(epoch, self.heights[i], point=f"{mark.id}/sensor")
            report = mark.locate(epoch, self.height, point=f"{mark.id}/report")
            locations.append(
                ReadingLocation(
                    row.id,
                    (*self.traverse.key, int(row.setup)),
                    row.id in accepted,
                    sensor,
                    report,
                )
            )
        return tuple(locations)


def transfer_traverse(traverse, *, heights, profiles, height, height_datum):
    """Prepare per-reading transfers without changing the original indications.

    Parameters
    ----------
    traverse : RelativeTraverse
        One reviewed traverse, including rejected readings.
    heights : mapping
        One scalar length per setup number. Use gmeterpy quantities to
        propagate uncertainty and repeat the same source within a setup.
    profiles : mapping
        Point labels to external VerticalSurveyFit or fixed VerticalGravityProfile.
        Reuse each fit across meters to retain shared coefficient effects.
    height : pint.Quantity or thegeodesy.metrology.Quantity
        Common scalar reporting height, positive upward.
    height_datum : str
        Local origin, identical to each supplied profile's datum.

    Returns
    -------
    LevelledTraverse
        Signed contributions with first-order uncertainty. Add these
        after calibrating indications.

    Raises
    ------
    ValueError
        For duplicate height correction, missing or invalid geometry,
        unverified coverage, station mismatch or incompatible datum.
    """
    rows = traverse.readings
    if "c_height" in rows.active_corrections:
        raise ValueError("Height correction already applied")
    table = rows.table
    if set(heights) != set(table.setup) or any(
        isinstance(k, bool) or not isinstance(k, Integral) for k in heights
    ):
        raise ValueError("Supply one sensor height for each setup")
    target = _height(height)
    sensors = {k: _height(v) for k, v in heights.items()}
    changes = {}
    used = []
    for point in table.point.unique():
        supplied = profiles.get(point)
        fitted = isinstance(supplied, VerticalSurveyFit)
        curve = supplied.profile if fitted else supplied
        if (
            not isinstance(curve, VerticalGravityProfile)
            or curve.station != point
            or curve.height_datum != height_datum
        ):
            raise ValueError(f"Check station and height datum for {point}")
        used.append(supplied)
        coeff = (
            supplied.amplitudes
            if fitted
            else Quantity.exact(np.array(curve.coefficients[1:]) * u.uGal)
        )
        for k in table.loc[table.point == point, "setup"].unique():
            changes[k] = _difference(curve, coeff, sensors[k], target)
    return LevelledTraverse(
        traverse,
        Quantity.stack(sensors[k] for k in table.setup),
        target,
        height_datum,
        Quantity.stack(changes[k] for k in table.setup),
        tuple(used),
    )


def vertical_closures(ties):
    """Identify independent edges and signed closures within each run.

    Parameters
    ----------
    ties : pandas.DataFrame
        Directed ties as for fit_vertical_survey, with unique row IDs.

    Returns
    -------
    pandas.DataFrame
        In input order, tree_edge identifies a spanning forest, components
        counts connected components per run and closure_ugal is observed
        minus the tree path prediction in µGal (NaN on tree edges).
        Select only tree edges for consistent differences of the same
        levels. Keep independently measured ties with their own covariance.

    Raises
    ------
    ValueError
        For missing IDs, nonfinite values or coincident endpoints.
    """
    return _vertical_graph(ties)[0]


def _vertical_graph(ties):
    """Recover relative levels and a spanning forest, one zero per component."""
    levels = {}
    if not _valid_tie_ids(ties.index) or ties.runn.isna().any() or ties.empty:
        raise ValueError("Check run and tie IDs")
    result = pd.DataFrame(index=ties.index)
    result["closure_ugal"] = np.nan
    result["components"] = 0
    for run, group in ties.groupby(ties.runn, sort=False, observed=True):
        # Each component has its own arbitrary zero until an edge joins it.
        components = {}
        potentials = {}
        for key, start, end, dg in group[["level_1", "level_2", "delta_g"]].itertuples(
            name=None
        ):
            if start == end or not np.isfinite([start, end, dg]).all():
                raise ValueError("Expected finite ties between distinct levels")
            for h in (start, end):
                components.setdefault(h, {h})
                potentials.setdefault(h, 0.0)
            shift = dg - (potentials[end] - potentials[start])
            left, right = components[start], components[end]
            if left is right:
                result.at[key, "closure_ugal"] = shift
                continue
            if len(left) < len(right):
                left, right, shift = right, left, -shift
            for h in right:
                potentials[h] += shift
                components[h] = left
            left.update(right)
        blocks = {id(c): c for c in components.values()}
        levels[run] = []
        for block in blocks.values():
            heights = sorted(block)
            levels[run].append(
                (np.array(heights) / 1000, np.array([potentials[h] for h in heights]))
            )
        result.loc[group.index, "components"] = len(blocks)
    result["tree_edge"] = result.closure_ugal.isna()
    return result, levels
