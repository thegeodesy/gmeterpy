"""Absolute, relative and vertical gravity observations at one survey epoch."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
import pandas as pd
from thegeodesy import analysis, u
from thegeodesy.conventions import tide_system
from thegeodesy.metrology import Quantity, propagate

from gmeterpy.survey.relative import _label

from .network import RelativeDesign
from .occupations import AbsoluteOccupation, _same_height
from .robust import _huber_columns, _huber_options
from .vertical import _height


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class VerticalTie:
    """One measured change in downward gravity along a station vertical.

    Parameters
    ----------
    id : str
        Stable source observation identifier, unique across the survey.
    station : str
        Point label in the relative network.
    start, end : str
        Height identifiers for the lower or upper endpoints in measurement
        order. Reuse the identifier of a repeated height observation.
    gravity : thegeodesy.metrology.Quantity
        Scalar end minus start acceleration with signed uncertainty sources.
        Stored in µGal. Preserve shared readings across differences.
    epoch, height_datum, tide_system : str
        Survey epoch, local origin of upward heights and permanent tide
        convention. No correction is applied here.

    Raises
    ------
    ValueError
        For missing labels, identical endpoints or invalid gravity.
    """

    id: str
    station: str
    start: str
    end: str
    gravity: Quantity
    epoch: str
    height_datum: str
    tide_system: str

    def __post_init__(self):
        for key in ("id", "station", "start", "end", "epoch", "height_datum"):
            object.__setattr__(self, key, _label(getattr(self, key), key))
        object.__setattr__(self, "tide_system", tide_system(self.tide_system))
        if self.start == self.end:
            raise ValueError("A vertical tie needs distinct endpoints")
        if not isinstance(self.gravity, Quantity) or self.gravity.nominal.ndim:
            raise ValueError("Supply one measured gravity difference")
        object.__setattr__(self, "gravity", self.gravity.to(u.uGal))


@dataclass(frozen=True, slots=True, eq=False)
class JointGravityFit:
    """Station gravities, meter terms and vertical profiles with joint uncertainty.

    All entries in ``parameters`` are in µGal in ``labels`` order. The absolute
    gravities refer to the network reporting height ``height``. Meter zeros
    retain the local reference of ``relative``. Drift is the increment in one
    hour. Profile amplitudes multiply increasing powers of height in metres.

    ``observations`` and ``residuals`` follow ``observation_ids`` in µGal, with
    relative rows first, occupations second and vertical ties last.
    ``heights`` and ``adjusted_heights`` follow ``height_ids`` in metres, with
    any sensor installations appended as (model, serial, loop, setup) keys.
    Residuals are observed minus adjusted. Use quantity covariance across
    these vectors to retain shared sources. ``dof`` counts redundant
    conditions. ``chi_square`` uses the supplied uncertainties for least
    squares and is None with Huber loss.

    For a robust fit ``huber`` gives the local solution of the centred
    condition equations. Its station terms are relative to the reference
    apart from the datum itself. Use ``parameters`` on this joint fit for
    the restored absolute gravities and their propagated uncertainties.
    Otherwise ``huber`` is None.
    """

    relative: RelativeDesign
    occupations: tuple[AbsoluteOccupation, ...]
    vertical_ties: tuple[VerticalTie, ...]
    height: u.Quantity
    labels: tuple
    parameters: Quantity
    observation_ids: tuple
    observations: Quantity
    residuals: Quantity
    height_ids: tuple
    heights: Quantity
    adjusted_heights: Quantity
    chi_square: float | None
    dof: int
    iterations: int
    huber: analysis.HuberImplicitAdjustment | None = field(default=None, repr=False)
    _huber_table: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def huber_table(self):
        """Return Huber groups, cutoffs, radii and weights or None for least squares.

        The tagged IDs follow ``observation_ids`` then ``height_ids``.
        Dimensionless diagnostics repeat for all rows of a group.
        Exact rows have zero correction even in a downweighted group.
        """
        return None if self._huber_table is None else self._huber_table.copy()

    @property
    def gravity(self):
        """Absolute gravities in µGal in ``relative.points`` order."""
        return Quantity.stack(
            self.parameter("gravity", p) for p in self.relative.points
        )

    @property
    def height_residuals(self):
        """Observed minus adjusted heights in metres in ``height_ids`` order."""
        return self.heights - self.adjusted_heights

    def parameter(self, kind, key):
        """Read a fitted parameter in its physical units.

        Parameters
        ----------
        kind : {'gravity', 'zero', 'drift', 'shift', 'profile'}
            Absolute gravity, meter intercept, drift rate, step or local
            polynomial coefficient.
        key : str, tuple or InstrumentShift
            Point, state, traverse, event or (point, power) from ``labels``.

        Returns
        -------
        thegeodesy.metrology.Quantity
            Scalar in µGal, µGal/h for drift or µGal divided by metres
            to the given power for a profile coefficient.

        Raises
        ------
        KeyError
            If the term is absent.
        """
        if (kind, key) not in self.labels:
            raise KeyError((kind, key))
        value = self.parameters[self.labels.index((kind, key))]
        if kind == "profile":
            return value / u.m ** key[1]
        return value / u.h if kind == "drift" else value


def _check_survey(relative, occupations, ties):
    if (
        not isinstance(relative, RelativeDesign)
        or relative.model.weighting != "covariance"
    ):
        raise ValueError("Bind a relative design with covariance weighting")
    if not occupations or not all(
        isinstance(o, AbsoluteOccupation) for o in occupations
    ):
        raise ValueError("Supply absolute occupations")
    if not ties or not all(isinstance(t, VerticalTie) for t in ties):
        raise ValueError("Supply vertical ties")

    ids = set(relative.table.id)
    for item in relative.traverses:
        ids.update(item.traverse.readings.ids)
        ids.update(item.calibration.contributors)
        level = item.levels.height
        if level.uncertainty.missing or level.uncertainty.std.magnitude != 0:
            raise ValueError("Use a fixed reporting height")
    for block in relative.tie_blocks:
        ids.update(block.contributors)
        ids.update(block.calibration_ids)

    if relative.traverses:
        first = relative.traverses[0]
        height, datum = first.levels.height.nominal, first.levels.height_datum
        tide = tide_system(first.traverse.tide_system)
    else:
        block = relative.tie_blocks[0]
        height, datum = block.height, block.height_datum
        tide = tide_system(block.tide_system)

    marks = {}
    for record in (*occupations, *ties):
        if record.station not in relative.points:
            raise ValueError("Unknown station in the relative network")
        if record.tide_system != tide or record.height_datum != datum:
            raise ValueError("Check tide system and height datum")
        if isinstance(record, AbsoluteOccupation):
            if (
                marks.setdefault(record.station, record.point) != record.point
                or record.correction_basis != occupations[0].correction_basis
            ):
                raise ValueError("Check occupation marks and correction basis")
            evidence = {record.acquisition_id, *record.observation_ids}
        else:
            if record.epoch != relative.epoch:
                raise ValueError("Check vertical tie epoch")
            evidence = {record.id}
        if ids.intersection(evidence):
            raise ValueError("Repeated observation or calibration evidence")
        ids.update(evidence)
    return height


def _gravity_rows(relative, occupations, ties, levels, sites):
    """Recover sensor readings at profiled points before any external transfer."""
    table = relative.table
    values = [relative.values[i] for i in range(len(table))]
    sensors = {}
    positions = {key: i for i, key in enumerate(table.id)}
    for item in relative.traverses:
        if not item.levels.profiles:
            continue
        for row in item.table.itertuples():
            if row.accepted and row.point in sites:
                index = positions[row.id]
                values[index] = item.indications[row.Index]
                key = (*item.traverse.key, row.setup)
                levels.setdefault(key, item.levels.heights[row.Index])
                sensors[index] = (row.point, key)

    ids = [*table.id]
    for occupation in occupations:
        ids.append(occupation.acquisition_id)
        values.append(occupation.gravity)
    for tie in ties:
        ids.append(tie.id)
        values.append(tie.gravity)
    return tuple(ids), Quantity.stack(values), sensors


def _check_coverage(endpoints, levels, occupations, sensors, height):
    """Check nominal transfer endpoints against each measured vertical range."""
    for point in set(endpoints.values()):
        survey = [levels[key].nominal for key, p in endpoints.items() if p == point]
        low, high = min(survey), max(survey)
        targets = [o.height for o in occupations if o.station == point]
        targets.extend(levels[key].nominal for p, key in sensors.values() if p == point)
        for target in targets:
            if _same_height((target, height)):
                continue
            for value in (target, height):
                if (value < low and not _same_height((value, low))) or (
                    value > high and not _same_height((value, high))
                ):
                    raise ValueError(f"Outside measured height range at {point}")


def _conditions(relative, occupations, ties, levels, sensors, height, degree):
    """Assemble constant columns and signed contributions of each measured height."""
    sites = tuple(dict.fromkeys(t.station for t in ties))
    labels = (("gravity", relative.model.reference), *relative.labels)
    columns = {}
    for point in sites:
        columns[point] = slice(len(labels), len(labels) + degree)
        labels += tuple(("profile", (point, k)) for k in range(1, degree + 1))

    nr = relative.values.nominal.size
    n = nr + len(occupations) + len(ties)
    fixed = np.zeros((n, len(labels)))
    fixed[:nr, 1 : 1 + len(relative.labels)] = relative.matrix
    powers = np.arange(1, degree + 1)
    h0 = height.magnitude**powers
    positions = {key: i for i, key in enumerate(levels)}
    terms = []
    for row, (point, key) in sensors.items():
        fixed[row, columns[point]] = -h0
        terms.append((row, columns[point], positions[key], 1))

    for row, occupation in enumerate(occupations, start=nr):
        point = occupation.station
        fixed[row, 0] = 1
        if point != relative.model.reference:
            fixed[row, labels.index(("gravity", point))] = 1
        if point in sites:
            fixed[row, columns[point]] = occupation.height.magnitude**powers - h0
        elif not _same_height((occupation.height, height)):
            raise ValueError(f"Need vertical ties at {point} for a height transfer")

    for row, tie in enumerate(ties, start=nr + len(occupations)):
        col = columns[tie.station]
        terms.append((row, col, positions[tie.start], -1))
        terms.append((row, col, positions[tie.end], 1))

    def model(parameters, observations):
        design = fixed.copy()
        derivative = -np.eye(n, observations.size)
        for row, col, index, sign in terms:
            h = observations[n + index]
            design[row, col] += sign * h**powers
            derivative[row, n + index] += sign * (
                parameters[col] @ (powers * h ** (powers - 1))
            )
        return design @ parameters - observations[:n], design, derivative

    def curvature(parameters, observations, multipliers):
        """Differentiate the signed polynomial terms of the weighted conditions."""
        p = len(parameters)
        size = p + len(observations)
        hessian = np.zeros((size, size))
        for row, col, index, sign in terms:
            h = observations[n + index]
            j = p + n + index
            weight = sign * multipliers[row]
            mixed = weight * powers * h ** (powers - 1)
            hessian[col, j] += mixed
            hessian[j, col] += mixed
            if degree == 2:
                hessian[j, j] += 2 * weight * parameters[col.stop - 1]
        return hessian

    return labels, fixed, model, curvature


def _joint_rows(relative, ids, levels):
    """Keep gravity and height IDs distinct, linking each setup to its sensor."""
    keys = [("gravity", key) for key in ids] + [("height", key) for key in levels]
    table = pd.DataFrame({"id": keys})
    if relative.traverses:
        setups = keys.copy()
        for i, row in enumerate(relative.table.itertuples()):
            if isinstance(row.traverse, tuple):
                setups[i] = ("height", (*row.traverse, int(row.setup)))
        table["setup"] = setups
    return table


def _joint_covariance(gravity, heights, sources=(), shared=None):
    """Assemble µGal and metre blocks in the basis used for Gaussian effects."""
    if sources:
        # The solver subtracts F Fᵀ. A different summation order can leave
        # negative variances for measurements wholly explained by F.
        def independent(block):
            effects = {s: r for s, r in block.responses.items() if s not in sources}
            return Quantity.from_responses(block.nominal, effects)

        gravity, heights = independent(gravity), independent(heights)
    cross = gravity.covariance(heights).magnitude
    covariance = np.block(
        [
            [gravity.covariance(gravity).magnitude, cross],
            [cross.T, heights.covariance(heights).magnitude],
        ]
    )
    if shared is not None:
        covariance += shared @ shared.T
    return covariance


def fit_joint_gravity(
    relative,
    occupations,
    vertical_ties,
    *,
    heights,
    degree=1,
    allow_extrapolation=False,
    max_iterations=None,
    huber=None,
):
    r"""Estimate absolute gravity, meter terms and local vertical profiles together.

    Parameters
    ----------
    relative : RelativeDesign
        One stable epoch bound with covariance weighting and a fixed common
        reporting height. At points with vertical ties use calibrated sensor
        indications and installation heights in place of any earlier transfer.
        Other readings and reduced ties enter at their reporting height.
    occupations : iterable of AbsoluteOccupation
        Absolute anchors with one correction basis. Map each station name
        to the same physical mark as the corresponding relative point.
        Include reporting-height errors in occupation gravity. Supplying
        a visit declares that it belongs to the relative survey epoch.
    vertical_ties : iterable of VerticalTie
        Measured end-minus-start differences for the same epoch, tide
        convention and height datum. Supply at least one tie and one
        occupation. Do not reuse field evidence across reductions.
    heights : mapping of str to pint.Quantity or thegeodesy.metrology.Quantity
        Upward scalar lengths keyed by the tie endpoint IDs. Ordinary
        lengths are exact. Use the same ID for one measured height and
        shared uncertainty sources for correlated measurements.
    degree : {1, 2}, optional
        Profile degree at points with vertical ties. Defaults to one.
    allow_extrapolation : bool, optional
        By default require nominal heights for each transfer inside the
        measured vertical range. Extrapolation adds no model uncertainty.
    max_iterations : int, optional
        Positive limit on linearisations. Defaults to 30 for least squares
        and to ``huber.max_iterations`` for a Huber fit.
    huber : Huber, optional
        Apply Huber loss to independent groups of observation errors.
        Omit for quadratic loss. Default groups separate every observation,
        including exact heights. Use ``groups="setup"`` to group each
        installation's readings and its sensor height, leaving other
        observations separate. Alternatively map each ``("gravity", id)``
        and ``("height", id)`` to a group label. Gravity IDs are the
        relative row IDs, occupation acquisition IDs and vertical tie IDs,
        in that order. Height IDs follow the input mapping, then the
        sensor (model, serial, loop, setup) keys at profiled stations.
        Include exact heights in the mapping. Specify trusted Gaussian
        sources by identity from the measured quantities.

    Returns
    -------
    JointGravityFit
        Absolute gravities at the reporting height, meter and profile
        parameters, adjusted heights and residuals with first-order
        uncertainty from the full supplied covariance.

    Raises
    ------
    ValueError
        For invalid metadata or geometry, unresolved uncertainties,
        singular condition covariance, insufficient design rank or
        an undefined local Huber sensitivity.
    thegeodesy.analysis.ConvergenceError
        If the implicit adjustment fails to converge.

    Notes
    -----
    Downward gravity is positive. Following the local gradient convention
    of Wziontek et al. [1]_, measure height :math:`h` upwards in metres
    from the local mark. With reporting height :math:`h_0`, write

    .. math::

        g_p(h) = G_p + \sum_{k=1}^d a_{pk}(h^k-h_0^k).

    Here :math:`G_p` is gravity at point :math:`p` in µGal. Subtraction
    cancels the intercept for a vertical tie. Differentiating the
    polynomial gives :math:`\sum_k k a_{pk} h^{k-1}` with opposite signs
    at the two endpoints. The implicit adjustment uses these derivatives
    to adjust measured heights together with gravity. Meter readings use
    :math:`g_p(h)-G_{\mathrm{ref}}` plus the bound meter terms.
    The unweighted fit at the observed heights supplies starting values.
    The solution is local. For least squares, uncertainties use the final
    linearisation from ``thegeodesy.analysis.adjust_implicit`` and omit
    curvature terms.

    The robust fit uses ``thegeodesy.analysis.adjust_implicit_huber``.
    It applies the scalar rule in [2]_ (equation 17) to norms of
    externally standardised corrections in independent groups, keeping
    shared sources Gaussian. Exact heights remain fixed. First-order
    propagation includes changes in the weights and curvature of the
    conditions. For a signed term :math:`s a_k h^k` the mixed derivative
    is :math:`s k h^{k-1}` and the second height derivative is zero for
    a linear profile or :math:`2s a_2` for a quadratic profile.

    References
    ----------
    .. [1] Wziontek, H. et al. (2021). Status of the International Gravity
       Reference System and Frame. Journal of Geodesy, 95, 7, §3.8.
       https://doi.org/10.1007/s00190-020-01438-9
    .. [2] Duchnowski, R. and Wyszkowska, P. (2024). Robust procedures in
       processing measurements in geodesy and surveying: a review.
       Measurement Science and Technology 35, 052002, §3.
       https://doi.org/10.1088/1361-6501/ad28ec

    Examples
    --------
    In a synthetic survey gravity decreases by 300 µGal over one metre.
    Station B is 17 µGal above A in gravity at the common reporting level.

    >>> from thegeodesy import u
    >>> from thegeodesy.metrology import Quantity
    >>> from gmeterpy.analysis import (AbsoluteOccupation, RelativeGravityModel,
    ...     RelativeTieBlock, VerticalTie, fit_joint_gravity)
    >>> labels = dict(epoch="spring", height_datum="mark", tide_system="zero-tide")
    >>> line = RelativeTieBlock(name="AB", state=("CG-5", "007", "day"),
    ...     reference="synthetic", contributors=("line-1",), pairs=(("A", "B"),),
    ...     gravity=Quantity([17] * u.uGal, uncertainty=1), height=20*u.cm, **labels)
    >>> model = RelativeGravityModel(reference="A", drift="none", weighting="covariance")
    >>> design = model.bind(epoch="spring", ties=[line])
    >>> visit = AbsoluteOccupation(station="A", point="bolt", instrument="AG",
    ...     start="2025-04-01", end="2025-04-01", height=1.2*u.m, height_datum="mark",
    ...     tide_system="zero tide", correction_basis="survey", acquisition_id="abs-1",
    ...     reference="synthetic", gravity=Quantity(979999700*u.uGal, uncertainty=2))
    >>> tie = VerticalTie(id="V1", station="A", start="low", end="high",
    ...     gravity=Quantity(-300*u.uGal, uncertainty=1), **labels)
    >>> levels = {"low": 20*u.cm, "high": Quantity(120*u.cm, uncertainty=0.1)}
    >>> fit = fit_joint_gravity(design, [visit], [tie], heights=levels)
    >>> float(fit.parameter("gravity", "B").nominal.magnitude)
    980000017.0

    Four independent ties share the same measured heights. The last
    differs by 8 µGal. Inspect its weight alongside the fitted gradient.

    >>> from dataclasses import replace
    >>> from gmeterpy.analysis import Huber
    >>> ties = [replace(tie, id=f"V{i}", gravity=Quantity(g*u.uGal, uncertainty=1))
    ...         for i, g in enumerate([-300, -300, -300, -292])]
    >>> fit = fit_joint_gravity(design, [visit], ties, heights=levels,
    ...                         huber=Huber(cutoff=1))
    >>> round(float(fit.parameter("profile", ("A", 1)).nominal.m_as(u.uGal/u.m)), 5)
    -299.66667
    >>> round(float(fit.huber_table.huber_weight.iloc[5]), 5)
    0.13043
    """
    if (
        isinstance(degree, bool)
        or not isinstance(degree, Integral)
        or degree not in (1, 2)
    ):
        raise ValueError("Use degree 1 or 2")
    if not isinstance(allow_extrapolation, bool):
        raise ValueError("Expected a Boolean extrapolation choice")
    occupations, ties = tuple(occupations), tuple(vertical_ties)
    height = _check_survey(relative, occupations, ties)
    endpoints = {}
    for tie in ties:
        for key in (tie.start, tie.end):
            if endpoints.setdefault(key, tie.station) != tie.station:
                raise ValueError("A height ID must belong to one station")
    if not isinstance(heights, Mapping) or set(heights) != set(endpoints):
        raise ValueError("Supply one height per vertical endpoint ID")
    levels = {key: _height(value) for key, value in heights.items()}
    for tie in ties:
        if _same_height((levels[tie.start].nominal, levels[tie.end].nominal)):
            raise ValueError("Expected distinct vertical tie heights")

    ids, gravity, sensors = _gravity_rows(
        relative, occupations, ties, levels, set(endpoints.values())
    )
    if not allow_extrapolation:
        _check_coverage(endpoints, levels, occupations, sensors, height)
    measured = Quantity.stack(levels.values())
    labels, fixed, model, curvature = _conditions(
        relative, occupations, ties, levels, sensors, height, degree
    )
    if huber is None:
        covariance = _joint_covariance(gravity, measured)
    else:
        rows = _joint_rows(relative, ids, levels)
        settings = _huber_options(huber, rows, blocks=(gravity, measured))
        covariance = _joint_covariance(
            gravity, measured, huber.shared, settings["shared"]
        )

    # The origins are numerical constants. Keep sensitivities to the original data.
    origin = np.zeros(len(labels))
    origin[0] = occupations[0].gravity.nominal.magnitude
    origin[1 : 1 + len(relative.labels)] = relative._centre()
    values = gravity.nominal.magnitude - fixed @ origin
    observations = np.r_[values, measured.nominal.magnitude]

    # Start from the nominal geometry. A zero initial gradient would
    # suppress the entire variance of an exact tie at an uncertain height.
    _, design, _ = model(np.zeros(len(labels)), observations)
    initial = analysis.adjust_linear(design, values, np.ones(len(ids)))
    # Large inter-station differences would otherwise limit the attainable
    # closure. Shift only columns independent of measured heights.
    shift = initial.parameters.copy()
    shift[1 + len(relative.labels) :] = 0
    observations[: len(ids)] -= fixed @ shift
    table = None
    if huber is None:
        result = analysis.adjust_implicit(
            model,
            initial.parameters - shift,
            observations,
            covariance,
            max_iterations=30 if max_iterations is None else max_iterations,
        )
    else:
        if max_iterations is not None:
            settings["max_iterations"] = max_iterations
        result = analysis.adjust_implicit_huber(
            model,
            initial.parameters - shift,
            observations,
            covariance,
            curvature=curvature,
            **settings,
        )
        table = rows[["id"]].copy()
        _huber_columns(table, result, settings)

    # Change from contrasts to absolute gravities without shifting meter zeros.
    estimates = result.parameters + shift + origin
    gain = result.gain.copy()
    for i, (kind, _) in enumerate(labels[1:], 1):
        if kind == "gravity":
            estimates[i] += estimates[0]
            gain[i] += gain[0]

    n = len(ids)

    def uncertain(nominal, derivative):
        return propagate(
            nominal, (gravity, derivative[:, :n]), (measured, derivative[:, n:])
        )

    residual_gain = np.eye(n, covariance.shape[0]) - result.observation_gain[:n]
    return JointGravityFit(
        relative,
        occupations,
        ties,
        height,
        labels,
        uncertain(estimates * u.uGal, gain),
        ids,
        gravity,
        uncertain(result.residuals[:n] * u.uGal, residual_gain),
        tuple(levels),
        measured,
        uncertain(result.adjusted_observations[n:] * u.m, result.observation_gain[n:]),
        result.chi_square if huber is None else None,
        result.degrees_of_freedom,
        result.iterations,
        result if huber is not None else None,
        table,
    )
