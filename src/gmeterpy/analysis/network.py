"""Single-epoch adjustment of calibrated relative gravity observations."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from thegeodesy import analysis, u
from thegeodesy.metrology import Quantity, propagate

from gmeterpy.survey import RelativeSurvey
from gmeterpy.survey.relative import _label

from ._linear import transform
from .differences import _directed_differences, _GravitySeries
from .loop_differences import _standard_errors
from .meter_comparison import _check_levels, _reading_noise
from .reduced import _append_ties, _validate_blocks
from .robust import _fit_huber

if TYPE_CHECKING:
    from .reml import REMLFit


@dataclass(frozen=True, slots=True)
class InstrumentShift:
    """Estimate an additive change at a known UTC event on one physical meter.

    Parameters
    ----------
    meter : tuple of str
        (Model, serial) pair.
    at : str or datetime
        ISO timestamp with a UTC offset. The first reading at or after
        the event includes the shift. A positive shift raises indications.
        The effect lasts to the end of the same continuity state.
    """

    meter: tuple[str, str]
    at: str | datetime

    def __post_init__(self):
        if not isinstance(self.meter, tuple) or len(self.meter) != 2:
            raise ValueError("Specify a physical meter for each shift")
        if isinstance(self.at, str):
            datetime.fromisoformat(self.at)
        stamp = pd.Timestamp(self.at)
        if stamp.tz is None:
            raise ValueError("Specify the UTC offset of the shift")
        object.__setattr__(self, "at", stamp.tz_convert("UTC"))


class NetworkRankError(ValueError):
    """The requested gravity, zero, rate or shift parameters are inseparable."""

    def __init__(self, problem):
        self.problem = problem
        self.rank = problem.rank
        self.unresolved = tuple(
            k for k in problem.labels if not problem.estimable({k: 1})
        )
        super().__init__(
            f"Network rank {self.rank} of {len(problem.labels)}. "
            f"Check connectivity, drift coverage and shifts for {self.unresolved}"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class RelativeGravityModel:
    """Specify a relative survey at one epoch, with a local gravity datum.

    Parameters
    ----------
    reference : str
        Retained point whose relative gravity is fixed at zero.
    drift : {'linear','none'}
        A separate rate per traverse in elapsed UTC hours from its
        original origin, or no drift.
    weighting : {'reading','covariance','equal','setup','reml'}, optional
        Default to inverse independent reading variances at nominal
        scales. Use 'covariance' for fixed positive definite full input
        covariance, 'equal' for unit weights per reading or 'setup'
        for a provisional unit total per independent installation.
        Choose 'setup' only for comparable installations, including
        across meters. All choices propagate shared effects separately
        and keep missing uncertainty unresolved.
    reml_terms : sequence of str, optional
        Use only with 'reml' weighting to request an empirical trial
        on the active observations. Specify the contributions accepted
        by ``scintrex_variances``. Each revision re-estimates the
        selected coefficients. Only the weights change. Propagated
        uncertainty still uses the original sources at fixed weights.
    setup_weights : iterable of (tuple, float), optional
        Override specific totals in 'setup' mode. Each key is (model,
        serial, loop, one-based setup). Use finite positive dimensionless
        totals. An empty installation keeps its override for reinstatement.
    shifts : iterable of InstrumentShift, optional
        Known event times at which to estimate steps. Defaults to none.

    Notes
    -----
    The prediction is point gravity plus one zero per declared continuous
    meter state, traverse drift and applicable steps. Sharing a zero
    asserts equal intercepts at the respective traverse time origins.
    Gravity is positive down. The datum imposes no absolute observation.
    Corrections stay fixed at the supplied inputs. Under 'reading' or
    'covariance' weighting a Huber fit holds the base covariance fixed
    and updates a precision multiplier for each group until convergence.
    This dense solver targets small surveys with fixed calibration estimates.
    """

    reference: str
    drift: str
    weighting: str = "reading"
    shifts: tuple[InstrumentShift, ...] = ()
    setup_weights: tuple = ()
    reml_terms: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "reference", _label(self.reference, "reference"))
        if self.drift not in ("linear", "none") or self.weighting not in (
            "reading",
            "equal",
            "setup",
            "reml",
            "covariance",
        ):
            raise ValueError("Invalid network drift or weighting")
        terms = tuple(self.reml_terms)
        if self.weighting == "reml":
            from .variance import _variance_terms

            _variance_terms(terms)
        elif terms:
            raise ValueError("Specify reml_terms only with reml weighting")
        object.__setattr__(self, "reml_terms", terms)
        overrides = {}
        for key, total in self.setup_weights:
            if (
                self.weighting != "setup"
                or not isinstance(key, tuple)
                or len(key) != 4
                or not all(isinstance(s, str) and s.strip() for s in key[:3])
                or not isinstance(key[-1], Integral)
                or isinstance(key[-1], bool)
                or key[-1] < 1
                or key in overrides
                or not isinstance(total, Real)
                or isinstance(total, bool)
                or not np.isfinite(float(total))
                or total <= 0
            ):
                raise ValueError(
                    "Supply distinct installation keys and positive setup weights in setup mode"
                )
            overrides[(*key[:3], int(key[-1]))] = float(total)
        object.__setattr__(self, "setup_weights", tuple(sorted(overrides.items())))
        steps = tuple(self.shifts)
        if not all(isinstance(step, InstrumentShift) for step in steps) or len(
            set(steps)
        ) != len(steps):
            raise ValueError("Supply distinct instrument shifts")
        object.__setattr__(self, "shifts", steps)

    def bind(self, traverses=(), *, epoch, ties=()):
        """Build and inspect the equations without estimating parameters.

        Parameters
        ----------
        traverses : iterable of CalibratedTraverse, optional
            Reviewed, calibrated pre-drift readings at a common reporting
            level. A physical state must retain the same scale, correction
            basis and configuration across traverses.
        epoch : str
            Label for the interval of assumed station stability.
        ties : iterable of RelativeTieBlock, optional
            Additional or standalone reduced observations. Use full
            covariance weighting. No rate or zero is fitted for a block.
            Do not reuse its readings or an eliminated meter state.

        Returns
        -------
        RelativeDesign
            Ordered observations, labelled design, signed effects and
            rank information, including for a deficient network.

        Raises
        ------
        ValueError
            For incompatible readings or an unavailable reference,
            scale, event or weighting choice.
        """
        items = tuple(traverses)
        epoch = _label(epoch, "epoch")
        blocks = tuple(ties)
        survey = None
        if items:
            _check_levels(items)
            survey = RelativeSurvey((t.traverse for t in items), epoch)
            by_key = {item.traverse.key: item for item in items}
            items = tuple(by_key[t.key] for t in survey.traverses)
        if blocks:
            if self.weighting not in ("covariance", "reml"):
                raise ValueError("Use covariance weighting for reduced ties")
            blocks = _validate_blocks(items, blocks, epoch)
        elif not items:
            raise ValueError("Supply traverses or reduced ties")
        return _assemble(self, items, survey, blocks, epoch)

    def adjust(self, traverses=(), *, epoch, ties=(), huber=None):
        """Estimate gravity, instrument zeros, optional drift and shifts.

        Parameters
        ----------
        traverses : iterable of CalibratedTraverse, optional
            Compatible inputs as for ``bind``. Exclusions leave time
            origins fixed. Input selections remain unchanged.
        epoch : str
            Survey identifier for one epoch of stable gravity.
        ties : iterable of RelativeTieBlock, optional
            Directed observations as for ``bind``. Supply only for
            covariance weighting. Drift options apply to raw readings.
        huber : Huber, optional
            Apply Huber loss with fixed 'reading' or 'covariance' scales.
            The default retains the chosen least-squares adjustment.

        Returns
        -------
        RelativeNetworkFit
            Estimates, covariance and observed minus fitted residuals.

        Raises
        ------
        NetworkRankError
            If some parameters are inseparable. Inspect ``problem`` on
            the exception for individually estimable contrasts.
        ValueError
            For incompatible inputs, invalid observation covariance or
            an undefined local sensitivity.
        thegeodesy.analysis.ConvergenceError
            If the Huber weights fail to stabilise.
        """
        return self.bind(traverses, epoch=epoch, ties=ties).adjust(huber=huber)


def _state_check(first, item):
    a, b = first.calibration, item.calibration
    delta = a.factor - b.factor
    if (
        a.key != b.key
        or a.basis != b.basis
        or a.valid_from != b.valid_from
        or a.valid_until != b.valid_until
        or delta.nominal.magnitude != 0
        or delta.uncertainty.missing
        or delta.uncertainty.std.magnitude != 0
        or first.traverse.readings.active_corrections
        != item.traverse.readings.active_corrections
    ):
        raise ValueError(
            "Check scale, shared uncertainty and corrections within a meter state"
        )


def _assemble(model, items, survey, blocks, epoch):
    frames = []
    values = []
    variances = []
    states = {}
    totals = dict(model.setup_weights)
    available = set()
    for item in items:
        t = item.traverse
        _state_check(states.setdefault(t.state, item), item)
        all_rows = item.table
        rows = all_rows.loc[all_rows.accepted].sort_values("number").copy()
        if rows.empty:
            raise ValueError(f"No accepted readings for {t.key}")
        rows["traverse"] = [t.key] * len(rows)
        rows["state"] = [t.state] * len(rows)
        rows["elapsed_h"] = (rows.utc - t.readings.origin).dt.total_seconds() / 3600
        frames.append(rows)
        indices = rows.index.to_numpy()
        observed = item.values[indices]
        values.extend(observed[i] for i in range(len(rows)))
        if model.weighting == "setup":
            available.update((*t.key, k) for k in all_rows.setup.unique())
            counts = rows.groupby("setup").setup.transform("size")
            variances.extend(
                float(count) / totals.get((*t.key, k), 1.0)
                for k, count in zip(rows.setup, counts, strict=True)
            )
        if model.weighting == "reading":
            errors = _reading_noise(item)[indices].uncertainty
            if errors.missing or np.any(errors.std.magnitude <= 0):
                raise ValueError(
                    "Provide positive reading uncertainties or select equal weights"
                )
            variances.extend(errors.std.magnitude**2)

    if totals.keys() - available:
        raise ValueError("Unknown installation in setup weights")
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    points = tuple(table.point.unique()) if frames else ()
    terms = {
        ("gravity", p): table.point.eq(p).to_numpy()
        for p in points
        if p != model.reference
    }
    for state in states:
        terms["zero", state] = table.state.isin([state]).to_numpy()
    if model.drift == "linear" and items:
        for t in survey.traverses:
            terms["drift", t.key] = (
                table.traverse.isin([t.key]).to_numpy() * table.elapsed_h.to_numpy()
            )
    for shift in model.shifts:
        eligible = []
        for state in states:
            if state[:2] != shift.meter:
                continue
            span = table.loc[table.state.isin([state]), "utc"]
            if span.min() < shift.at <= span.max():
                eligible.append(state)
        if len(eligible) != 1:
            raise ValueError(
                "A shift needs retained readings on both sides within one state"
            )
        terms["shift", shift] = (
            table.state.isin(eligible) & (table.utc >= shift.at)
        ).to_numpy()
    if blocks:
        points, terms = _append_ties(
            blocks, points, terms, frames, values, model.reference
        )
        table = pd.concat(frames, ignore_index=True)
    if model.reference not in points:
        raise ValueError("The reference must be observed")
    return _problem(
        model,
        items,
        survey,
        points,
        terms,
        table,
        Quantity.stack(values),
        np.asarray(variances),
        blocks,
        epoch,
    )


def _problem(
    model, items, survey, points, terms, table, values, variances, blocks, epoch
):
    design = np.column_stack(list(terms.values())).astype(float)
    norms = np.linalg.norm(design, axis=0)
    norms[norms == 0] = 1
    _, s, right = np.linalg.svd(design / norms, full_matrices=len(table) < len(terms))
    rank = int(np.count_nonzero(s > max(design.shape) * np.finfo(float).eps * s[0]))
    return RelativeDesign(
        model,
        items,
        survey,
        points,
        tuple(terms),
        values,
        rank,
        table,
        design,
        right[rank:],
        norms,
        variances,
        blocks,
        epoch,
    )


@dataclass(frozen=True, slots=True, eq=False)
class RelativeDesign:
    """Resolved equations for one relative network before weighting.

    Columns in ``labels`` are point gravities, state zeros, drift
    increments over one hour and step amplitudes, all in µGal.
    ``values`` contains the indications in observation order.
    After an empirical adjustment, ``fit.problem.variance_fit``
    retains the estimated weights and their limitations.
    """

    model: RelativeGravityModel
    traverses: tuple
    survey: RelativeSurvey | None
    points: tuple
    labels: tuple
    values: Quantity
    rank: int
    _table: pd.DataFrame = field(repr=False)
    _matrix: np.ndarray = field(repr=False)
    _null: np.ndarray = field(repr=False)
    _norms: np.ndarray = field(repr=False)
    _variances: np.ndarray = field(repr=False)
    tie_blocks: tuple
    epoch: str
    variance_fit: REMLFit | None = field(default=None, repr=False)

    @property
    def matrix(self):
        """Detached design with rows matching ``table`` and columns matching ``labels``."""
        return self._matrix.copy()

    @property
    def table(self):
        """Detached active observations in design order."""
        return self._table.copy()

    def estimable(self, coefficients):
        """Check a linear combination for independence from unobservable directions.

        Parameters
        ----------
        coefficients : mapping
            Finite dimensionless multipliers keyed by parameter labels.
            Omitted parameters have zero coefficients.

        Returns
        -------
        bool
            Whether the contrast is orthogonal to the scaled design's
            numerical null space. This checks geometry only.

        Raises
        ------
        ValueError
            If a key or coefficient is invalid.
        """
        if not set(coefficients) <= set(self.labels):
            raise ValueError("Unknown network parameter")
        vector = (
            np.asarray([coefficients.get(k, 0) for k in self.labels], dtype=float)
            / self._norms
        )
        if not np.isfinite(vector).all():
            raise ValueError("Nonfinite contrast")
        tol = 32 * np.finfo(float).eps * max(self._matrix.shape)
        return bool(np.linalg.norm(self._null @ vector) <= tol * np.linalg.norm(vector))

    def working_covariance(self):
        """Return the base covariance before any Huber reweighting.

        Returns
        -------
        numpy.ndarray
            Fresh (n, n) array in ``table`` order. Units are µGal²
            for 'reading', 'reml' and 'covariance', dimensionless for 'equal'
            and 'setup'. The latter two describe relative weights only.

        Raises
        ------
        ValueError
            If an uncertainty source is unresolved or empirical
            weights have yet to be estimated.
        """
        if self.model.weighting == "reml":
            if self.variance_fit is None:
                raise ValueError("Estimate trial weights by adjustment first")
            return self.variance_fit.covariance().magnitude
        if self.model.weighting == "covariance":
            return self.values.covariance(self.values).magnitude
        if self.model.weighting in ("reading", "setup"):
            return np.diag(self._variances)
        return np.eye(len(self._table))

    def weighting(self):
        """Preview the active weights without solving the network.

        Returns
        -------
        pandas.DataFrame
            One row per observation with ID, scheme and provisional
            status. Diagonal rules show nominal weights, installation
            totals and any explicit override. Units are inverse µGal²
            for 'reading' or dimensionless for 'equal' and 'setup'.
            For full covariance inspect ``working_covariance()`` instead of
            attributing independent scalar weights to correlated data.

        Examples
        --------
        Use ``design.weighting()`` before ``design.adjust()`` to check
        how an exclusion redistributes the remaining weights.
        """
        rows = self.table
        mode = self.model.weighting
        out = rows[["id"]].assign(scheme=mode, provisional=mode in ("setup", "equal"))
        if "noise_record" in rows:
            out["noise_record"] = rows.noise_record
            out["noise_reference"] = rows.noise_reference
        if mode == "reml":
            out["reml_terms"] = [self.model.reml_terms] * len(rows)
            out["estimated"] = self.variance_fit is not None
        elif mode != "covariance":
            out["installation"] = [
                (*t, k) for t, k in zip(rows.traverse, rows.setup, strict=True)
            ]
            out["weight"] = 1.0 if mode == "equal" else 1 / self._variances
            out["total"] = out.groupby("installation").weight.transform("sum")
            out["override"] = out.installation.isin(dict(self.model.setup_weights))
        return out

    def _centre(self):
        """Numerical zero per parameter in µGal, fixed in the reduction map."""
        centre = np.zeros(len(self.labels))
        for i, (kind, _) in enumerate(self.labels):
            if kind == "zero":
                centre[i] = self.values.nominal.magnitude[np.argmax(self._matrix[:, i])]
        return centre

    def adjust(self, *, huber=None):
        """Solve the network on the retained observations.

        Parameters
        ----------
        huber : Huber, optional
            With 'reading', use the fixed standard uncertainties of the
            reading errors. Other effects still enter propagation. With
            'covariance', specify any shared Gaussian sources by identity
            from ``values.responses``. Group the remaining correlated
            rows together. Omit to retain the model's least-squares fit.

        Returns
        -------
        RelativeNetworkFit
            Gravity, instrument terms and residuals with the original
            source responses propagated through the local derivative.

        Raises
        ------
        NetworkRankError
            For deficient mean-model geometry.
        ValueError
            For unresolved variance components, failed convergence
            or a singular working covariance. Huber adjustment also
            requires a defined local sensitivity.
        thegeodesy.analysis.ConvergenceError
            If the Huber weights fail to stabilise.
        """
        if self.rank != len(self.labels):
            raise NetworkRankError(self)
        weights = self.model.weighting
        if huber is not None and weights not in ("reading", "covariance"):
            raise ValueError("Huber adjustment needs reading or covariance weighting")
        if weights == "reml" and self.variance_fit is None:
            from .reml import fit_reml
            from .variance import scintrex_variances

            study = scintrex_variances(self, terms=self.model.reml_terms)
            result = fit_reml(study)
            if not result.converged:
                raise ValueError(f"REML trial failed. {result.message}")
            return replace(self, variance_fit=result).adjust()

        # Remove large offsets before solving. These are numerical constants,
        # so sensitivities still use the gain on the original observations.
        centre = self._centre()
        y = self.values - (self._matrix @ centre) * u.uGal
        cov = self.working_covariance()
        data = self.table
        try:
            if huber is None:
                adjustment = analysis.adjust_linear(
                    self._matrix, y.nominal.magnitude, cov
                )
                gain = adjustment.gain
            else:
                adjustment = _fit_huber(
                    huber,
                    self._matrix,
                    y.nominal.magnitude,
                    cov,
                    data,
                    values=y if weights == "covariance" else None,
                )
                gain = adjustment.sensitivity().gain
        except ValueError as error:
            if weights != "reml":
                raise
            raise ValueError(
                "REML converged on the contrasts but the full network cannot "
                f"use the fitted weights. {error}. Review the components or "
                "select another weighting."
            ) from error

        beta = propagate(adjustment.parameters * u.uGal, (y, gain))
        residuals = y - transform(self._matrix, beta)
        residual = residuals.nominal.magnitude
        data["fitted_ugal"] = self.values.nominal.magnitude - residual
        data["residual_ugal"] = residual
        data["leverage"] = np.sum(self._matrix * gain.T, axis=1)
        data["residual_std_ugal"] = _standard_errors(residuals)
        cost = (
            adjustment.chi_square if huber is None and weights == "covariance" else None
        )
        return RelativeNetworkFit(
            self, beta + centre * u.uGal, residuals, cost, data, adjustment
        )


@dataclass(frozen=True, slots=True, eq=False)
class NetworkTies(_GravitySeries):
    """Adjusted end-minus-start differences with joint uncertainty."""

    pairs: tuple
    gravity: Quantity

    @property
    def table(self):
        """Directed ties and standard uncertainties in µGal."""
        return pd.DataFrame(self.pairs, columns=["start", "end"]).assign(
            delta_ugal=self.gravity.nominal.magnitude,
            std_ugal=_standard_errors(self.gravity),
        )


@dataclass(frozen=True, slots=True, eq=False)
class RelativeNetworkFit:
    """Estimated parameters and residuals at the adopted variance scale.

    ``parameters`` follows ``problem.labels`` in µGal, with drift expressed
    as a one-hour increment. ``chi_square`` is available only for least
    squares with full supplied covariance. The residuals are observed
    minus fitted. With Huber loss ``dof`` describes only the geometry.
    """

    problem: RelativeDesign
    parameters: Quantity
    residuals: Quantity
    chi_square: float | None
    _table: pd.DataFrame = field(repr=False)
    _adjustment: analysis.LinearAdjustment | analysis.HuberAdjustment = field(
        repr=False
    )

    @property
    def huber(self):
        """Huber diagnostics on centred observations, or None for least squares.

        Use ``parameters`` on the network fit for the physical meter zeros.
        The underlying fit subtracts the first indication of each state.
        ``fit.huber.diagnostics()`` tests a Gaussian reference model before
        Huber reweighting. With 'reading' it uses only the independent
        reading variances. Propagated network uncertainties include all
        supplied physical sources through their signed responses.
        """
        if isinstance(self._adjustment, analysis.HuberAdjustment):
            return self._adjustment
        return None

    @property
    def dof(self):
        """Number of observations minus design rank."""
        return len(self._table) - self.problem.rank

    @property
    def table(self):
        """Return fitted observations, residuals and local response to each reading.

        Leverage is the diagonal of the derivative of fitted values with
        respect to observations. With correlated errors it may fall
        outside [0, 1]. Huber fits include each row's group, dimensionless
        cutoff, radius and weight. None of these is a redundancy fraction.
        """
        return self._table.copy()

    def covariance(self):
        """Full parameter covariance in µGal², including one-hour drift increments."""
        return self.parameters.covariance(self.parameters)

    def parameter(self, kind, key):
        """Read gravity by point, zero by state, drift by traverse or shift by event.

        Parameters
        ----------
        kind : {'gravity','zero','drift','shift'}
            Estimated term. The reference gravity is exactly zero.
        key : str, tuple or InstrumentShift
            Identifier from ``problem.labels`` or the reference point.

        Returns
        -------
        thegeodesy.metrology.Quantity
            Scalar in µGal, or µGal/h for drift.

        Raises
        ------
        KeyError
            If the parameter does not exist.
        """
        if kind == "gravity" and key == self.problem.model.reference:
            return Quantity.exact(0 * u.uGal)
        if (kind, key) not in self.problem.labels:
            raise KeyError((kind, key))
        value = self.parameters[self.problem.labels.index((kind, key))]
        return value / u.h if kind == "drift" else value

    @property
    def gravity(self):
        """Point gravities in µGal in ``problem.points`` order including the datum."""
        return Quantity.stack(self.parameter("gravity", p) for p in self.problem.points)

    def conditional_covariance(self):
        """Evaluate parameter covariance under the trial variance model.

        Returns
        -------
        pint.Quantity
            Matrix in µGal² in parameter order, including one-hour drift
            increments. Conditions on the REML estimates as fixed and
            ignores their estimation uncertainty. ``covariance()`` uses
            the original measurement sources under the same weights.

        Raises
        ------
        ValueError
            If the fit has no empirical weighting trial.
        """
        if self.problem.variance_fit is None:
            raise ValueError("Requires a REML trial")
        return self._adjustment.covariance * u.uGal**2

    def diagnostics(self):
        """Review raw observations and residuals by installation and meter.

        Returns
        -------
        NetworkDiagnostics
            Detached tables in original acquisition order, including
            exclusions and empty installations. Reduced ties are reported
            separately since their individual readings are unavailable.

        Raises
        ------
        ValueError
            If the entire network consists of reduced differences.

        Examples
        --------
        For a fitted network, inspect ``fit.diagnostics().setups``
        before interpreting a large residual as a meter fault.
        """
        from .diagnostics import _diagnostics

        return _diagnostics(self)

    def ties(self, pairs=None):
        """Return adjusted gravity differences in the specified directions.

        Parameters
        ----------
        pairs : iterable of (str,str), optional
            Directed start and end point names, defaulting to all unordered
            pairs in first appearance order.

        Returns
        -------
        NetworkTies
            End minus start, in µGal. These estimates share information
            and their closed circuits vanish by construction.
        """
        return NetworkTies(
            *_directed_differences(self.problem.points, pairs, self.gravity)
        )
