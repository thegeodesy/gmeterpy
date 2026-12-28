"""Compare relative instruments using directed gravity differences."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd
from networkx.utils import UnionFind
from scipy.stats import chi2
from thegeodesy.metrology import Quantity

from gmeterpy.survey import RelativeSurvey

from .differences import _GravitySeries
from .loop_differences import LoopTies, _standard_errors
from .relative import _fit_indications, _indications_ugal


def _check_levels(items):
    from gmeterpy.meters.scintrex import CalibratedTraverse

    if not items or not all(isinstance(item, CalibratedTraverse) for item in items):
        raise ValueError("Supply calibrated traverses")
    ids = set()
    sources = set()
    for item in items:
        rows = item.traverse.readings.table
        ids.update(rows.id)
        sources.update(zip(rows.source, rows.source_line, strict=True))
    for item in items:
        c = item.calibration
        if ids.intersection(c.contributors) or sources.intersection(c.source_rows):
            raise ValueError("Calibration contributors overlap the survey")
    first = items[0]
    for item in items[1:]:
        if item.traverse.tide_system != first.traverse.tide_system:
            raise ValueError("Incompatible tide systems")
        if (
            item.levels.height_datum != first.levels.height_datum
            # Only tolerate unit conversion roundoff, not a survey tolerance.
            or not np.isclose(
                item.levels.height.nominal.magnitude,
                first.levels.height.nominal.magnitude,
                rtol=4 * np.finfo(float).eps,
                atol=0,
            )
        ):
            raise ValueError("Check reporting heights and height datums")


def _reading_noise(item):
    """Propagate only the independent indication noise at the nominal scale."""
    if item.noise is not None:
        return item.noise.reading
    return (
        _indications_ugal(item.traverse.readings.gravity)
        * item.calibration.factor.nominal
    )


def fit_calibrated_traverse(
    item, *, drift, weighting="uncertainty", reference=None, huber=None
):
    """Fit one calibrated traverse at its declared reporting level.

    Parameters
    ----------
    item : CalibratedTraverse
        Pre-drift indications with explicit calibration and height terms.
    drift : {'none','linear'}
        Estimate point intercepts alone or add a common rate in µGal/h.
    weighting : {'uncertainty','equal'}, optional
        Weight by inverse reading variances at the nominal scale or give
        each reading equal weight. Shared terms enter propagation only.
    reference : str, optional
        Retained point with local gravity zero. Defaults to the first.
    huber : Huber, optional
        Apply Huber loss to readings or groups under 'uncertainty'
        weighting. ``fit.huber.diagnostics()`` uses only the working
        reading covariance. Propagated uncertainties also include scale
        and height effects through their signed responses. Omit for
        least squares.

    Returns
    -------
    LoopAdjustment
        Relative gravity, drift, returns and directed differences with
        first-order effects of readings, scale and height transfer.
        The source record is available as ``calibrated``.

    Raises
    ------
    ValueError
        For invalid choices, empty selection, unavailable weights,
        deficient rank or undefined local sensitivity.
    thegeodesy.analysis.ConvergenceError
        If the Huber weights fail to stabilise.
    """
    _check_levels([item])
    if drift not in ("none", "linear") or weighting not in ("uncertainty", "equal"):
        raise ValueError("Invalid drift or weighting")
    rows = item.traverse.readings
    table = item.table
    active = table.loc[table.accepted].sort_values("number")
    indices = active.index.to_numpy()
    points = tuple(active.point.unique())
    if not points:
        raise ValueError("Need retained readings")
    if reference is None:
        reference = points[0]
    if reference not in points:
        raise ValueError("Reference needs a retained reading")
    return _fit_indications(
        rows,
        active.reset_index(drop=True),
        item.values[indices],
        _reading_noise(item)[indices],
        points,
        reference,
        drift,
        weighting,
        item.levels.height_datum,
        item.levels.profiles,
        item,
        huber=huber,
    )


@dataclass(frozen=True, slots=True)
class MeterConsistency:
    """Quadratic discrepancy and nominal Gaussian upper-tail probability.

    ``basis`` lists the independent directed pairs used. The degrees of
    freedom equal the size of this spanning forest.
    """

    basis: tuple
    chi_square: float
    dof: int
    p_value: float


@dataclass(frozen=True, slots=True, eq=False)
class MeterComparison(_GravitySeries):
    """Left minus right instrument differences on common directed ties.

    ``gravity`` is a vector of discrepancies in µGal in the requested
    order. Inspect ``left.fit`` and ``right.fit`` for the original
    measurements, calibration records, fitted rates and return checks.
    """

    epoch: str
    left: LoopTies
    right: LoopTies
    gravity: Quantity

    @property
    def table(self):
        """Signed discrepancies and marginal standard uncertainties in µGal.

        Standardized values are undefined for zero or missing variance.
        """
        z = self.gravity.nominal.magnitude
        std = np.array(_standard_errors(self.gravity))
        return pd.DataFrame(self.left.pairs, columns=["start", "end"]).assign(
            left_ugal=self.left.gravity.nominal.magnitude,
            right_ugal=self.right.gravity.nominal.magnitude,
            difference_ugal=z,
            std_ugal=std,
            standardized=np.divide(z, std, where=std > 0, out=np.full_like(z, np.nan)),
        )

    def consistency(self):
        """Test zero discrepancy using the joint covariance of independent contrasts.

        Returns
        -------
        MeterConsistency
            Chi-square and upper-tail probability assuming fixed Gaussian
            covariance and compatible, stable gravity across the survey.

        Raises
        ------
        ValueError
            For unresolved or numerically singular contrast uncertainty.

        Notes
        -----
        A reversed tie or circuit supplies no additional independent test.
        A large statistic can reflect incompatible reductions, systematic
        errors, real change or a deficient uncertainty model. The test
        cannot identify which meter is responsible.
        """
        groups = UnionFind()
        keep = []
        for i, (a, b) in enumerate(self.left.pairs):
            if groups[a] != groups[b]:
                keep.append(i)
                groups.union(a, b)
        contrast = self.gravity[keep]
        cov = contrast.covariance(contrast).magnitude
        std = np.sqrt(np.diag(cov))
        if not np.all(std > 0):
            raise ValueError("Unresolved or singular contrast uncertainty")
        corr = cov / std[:, None] / std
        if np.linalg.matrix_rank(corr) < len(keep):
            raise ValueError("Singular contrast covariance")
        white = np.linalg.solve(
            np.linalg.cholesky(corr), contrast.nominal.magnitude / std
        )
        cost = float(white @ white)
        return MeterConsistency(
            tuple(self.left.pairs[i] for i in keep),
            cost,
            len(keep),
            float(chi2.sf(cost, len(keep))),
        )


def compare_meters(left, right, *, epoch, drift, pairs=None, weighting="uncertainty"):
    """Compare two distinct calibrated meters at matched physical marks.

    Parameters
    ----------
    left, right : CalibratedTraverse
        Traverses with the same reporting height, origin convention and
        tide system. Confirm marks, UTC and correction compatibility first.
    epoch : str
        Identifier for a survey over which gravity is assumed stable.
    drift : {'linear','none'}
        Independent linear rates per traverse or no rate.
    pairs : iterable of (str, str), optional
        Requested (start, end) labels. The default connects common
        retained points in left acquisition order.
    weighting : {'uncertainty','equal'}, optional
        Inverse independent reading variances or equal reading weights.

    Returns
    -------
    MeterComparison
        Left minus right for each end-minus-start difference, retaining
        covariance across ties and across instruments through common sources.

    Raises
    ------
    ValueError, KeyError
        For incompatible inputs, missing points, too few common points,
        invalid choices or rank failure in either adjustment.
    """
    _check_levels([left, right])
    survey = RelativeSurvey((left.traverse, right.traverse), epoch)
    if len(survey.meters) != 2:
        raise ValueError("Choose two distinct physical meters")
    a, b = (
        fit_calibrated_traverse(t, drift=drift, weighting=weighting)
        for t in (left, right)
    )
    if pairs is None:
        pairs = pairwise(p for p in a.points if p in b.points)
    x = a.ties(pairs)
    y = b.ties(x.pairs)
    return MeterComparison(survey.epoch, x, y, x.gravity - y.gravity)
