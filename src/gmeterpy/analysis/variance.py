"""Error contrasts for variance studies on small linear gravity networks."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space
from thegeodesy import u
from thegeodesy.metrology import magnitude_in

from .meter_comparison import _reading_noise
from .network import RelativeDesign

_EPS = np.finfo(float).eps


def _readonly(x):
    a = np.array(x, dtype=float, copy=True)
    a.setflags(write=False)
    return a


def _covariance(a, n):
    x = np.asarray(a, dtype=float)
    if x.shape != (n, n) or not np.isfinite(x).all():
        raise ValueError("Supply a finite square covariance shape in observation order")
    tol = 16 * n * _EPS * np.max(np.abs(x))
    if (
        np.any(np.diag(x) < 0)
        or np.max(abs(x - x.T)) > tol
        or np.linalg.eigvalsh(x)[0] < -tol
    ):
        raise ValueError("Expected symmetric positive semidefinite shape")
    return (x + x.T) * 0.5


@dataclass(frozen=True, slots=True, eq=False)
class VarianceDesign:
    """Contrast geometry for a fixed linear model in µGal.

    Attributes
    ----------
    labels, units : tuple
        Coefficient keys in component order and their units (µGal²
        for additive variances or one for multipliers).
    values, matrix : numpy.ndarray
        Original observations in µGal and fixed design in row order.
    fixed, shapes : numpy.ndarray
        Fixed covariance in µGal² and stack of component matrices,
        shape (p, n, n). A multiplier acts on a shape in µGal².
    functional_rank, rank : int
        Rank of the mean model and number of independent variance
        combinations, respectively.
    contrasts, projected : numpy.ndarray
        Orthonormal contrast rows K with K X = 0 on the stochastic
        support, and the p projected matrices K Q Kᵀ.
    projected_fixed : numpy.ndarray
        Fixed covariance on the same contrast rows, in µGal².
    ambiguities : numpy.ndarray
        One row per unobservable direction in coefficient order.
        Adding any such direction leaves the contrast covariance
        unchanged, subject to nonnegativity.
    """

    labels: tuple
    units: tuple
    values: np.ndarray
    matrix: np.ndarray
    fixed: np.ndarray
    shapes: np.ndarray
    functional_rank: int
    rank: int
    contrasts: np.ndarray
    projected: np.ndarray
    projected_fixed: np.ndarray
    ambiguities: np.ndarray
    _normalized_null: np.ndarray
    _scales: np.ndarray

    @property
    def unresolved(self):
        """Labels whose coefficients cannot be isolated."""
        return tuple(k for k in self.labels if not self.estimable({k: 1}))

    def estimable(self, coefficients):
        """Check a combination of coefficients in their nominal units.

        Parameters
        ----------
        coefficients : mapping
            Finite numeric weights by label. Omitted labels receive
            zero. Make units compatible before combining coefficients.

        Returns
        -------
        bool
            Whether every unobservable direction cancels.

        Raises
        ------
        ValueError
            For an unknown label or nonfinite weight.
        """
        c = np.array([coefficients.get(k, 0) for k in self.labels], dtype=float)
        if not set(coefficients) <= set(self.labels) or not np.isfinite(c).all():
            raise ValueError("Invalid variance combination")
        c = c / self._scales
        return bool(
            np.linalg.norm(self._normalized_null @ c)
            <= 64 * _EPS * max(self.matrix.shape) * np.linalg.norm(c)
        )

    def covariance(self, coefficients):
        """Evaluate a candidate observation covariance without fitting.

        Parameters
        ----------
        coefficients : mapping
            Every label exactly once. Supply finite nonnegative scalar
            quantities in compatible units or numbers in ``units``.

        Returns
        -------
        pint.Quantity
            Full (n, n) covariance in µGal².

        Raises
        ------
        ValueError
            For incomplete or invalid coefficients.
        """
        q = self._vector(coefficients)
        return (self.fixed + np.einsum("i,ijk->jk", q, self.shapes)) * u.uGal**2

    def _vector(self, coefficients):
        if set(coefficients) != set(self.labels):
            raise ValueError("Supply all variance labels exactly once")
        q = np.asarray(
            [
                magnitude_in(coefficients[k], unit)
                if isinstance(coefficients[k], u.Quantity)
                else coefficients[k]
                for k, unit in zip(self.labels, self.units, strict=True)
            ],
            dtype=float,
        )
        if q.shape != (len(self.labels),) or not np.isfinite(q).all() or np.any(q < 0):
            raise ValueError("Expected nonnegative finite scalar coefficients")
        return q


def _project(k, shape):
    """Remove a common datum before multiplication to avoid cancellation."""
    n = len(shape)
    # Differencing cannot recover more than the resolution of the
    # supplied entries, e.g. a rounded outer product of a scale response.
    resolution = 2 * np.spacing(np.max(abs(shape)))
    if len(k) and np.linalg.norm(k.sum(axis=1)) <= 16 * _EPS * n:
        j = np.argmin(np.diag(shape))
        # K annihilates a common level. Difference both axes first,
        # preserving small reading errors on top of a large shared zero.
        a = shape - shape[j, :]
        shape = a - a[:, [j]]
    result = k @ shape @ k.T
    tol = max(resolution, 16 * n * _EPS * np.linalg.norm(shape))
    if np.linalg.norm(result) <= tol:
        return np.zeros_like(result)
    result = (result + result.T) / 2
    eigenvalues, axes = np.linalg.eigh(result)
    if eigenvalues[0] < -tol:
        raise ValueError("Expected positive semidefinite contrast covariance")
    if eigenvalues[0] < 0:
        result = (axes * np.maximum(eigenvalues, 0)) @ axes.T
    return result


def _support(y, k, parts):
    if not len(k):
        return k
    combined = np.zeros((len(k), len(k)))
    for shape in parts:
        part = _project(k, shape)
        scale = np.linalg.norm(part)
        if scale:
            combined += part / scale
    eig, axes = np.linalg.eigh(combined)
    tol = 16 * _EPS * max(k.shape) * len(parts)
    keep = eig > tol
    if not keep.all():
        # A leftover exact condition must also hold for the observations.
        if np.linalg.norm(axes[:, ~keep].T @ k @ y) > tol * np.linalg.norm(y):
            raise ValueError("Inconsistent deterministic observation contrast")
        return axes[:, keep].T @ k
    return k


def variance_design(values, matrix, components, *, fixed=None):
    """Determine which variances survive removal of the fitted mean model.

    Parameters
    ----------
    values : pint.Quantity
        Finite observed gravity vector of length n. Use a common
        downward-positive convention and explicit units.
    matrix : array_like
        Finite (n, m) linear design for predictions in µGal. Eliminate
        exact parameter constraints first. Rank deficiency is allowed.
    components : mapping
        Distinct labels to symmetric positive semidefinite (n, n)
        shapes. Dimensionless shapes multiply unknown variances in
        µGal². Covariance quantities multiply dimensionless factors.
        Supply each physical source only once, with all cross-terms.
    fixed : pint.Quantity, optional
        Known (n, n) covariance, default zero. Exclude every selected
        contribution. Use the same row order throughout.

    Returns
    -------
    VarianceDesign
        Rank and null directions of the projected components, after
        checking any deterministic contrasts on their common support.

    Raises
    ------
    ValueError
        For invalid inputs or inconsistent deterministic conditions.

    Notes
    -----
    Scale the design columns before forming an orthonormal left null
    space. Rank is the dimension of the span of the projected covariance
    shapes, normalized by Frobenius norm. It describes structural
    separation only. Near dependence can still give weak estimates.

    Examples
    --------
    >>> from thegeodesy import u
    >>> import numpy as np
    >>> d = variance_design([1,2,3]*u.uGal, np.ones((3,1)),
    ...                     {"reading": np.eye(3), "zero": np.ones((3,3))})
    >>> d.functional_rank, d.rank, d.unresolved
    (1, 1, ('zero',))
    """
    if (
        not isinstance(values, u.Quantity)
        or values.ndim != 1
        or not values.size
        or not components
    ):
        raise ValueError("Supply a gravity vector and named components")
    y = magnitude_in(values, u.uGal)
    n = len(y)
    x = np.asarray(matrix, dtype=float)
    if (
        x.ndim != 2
        or len(x) != n
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Check finite design and observation dimensions")
    base = (
        np.zeros((n, n))
        if fixed is None
        else _covariance(magnitude_in(fixed, u.uGal**2), n)
    )
    shapes = []
    units = []
    for component in components.values():
        value = u.Quantity(component)
        unit = u.dimensionless if value.dimensionless else u.uGal**2
        shapes.append(_covariance(magnitude_in(value, unit), n))
        units.append(u.uGal**2 if unit == u.dimensionless else u.dimensionless)
    shapes = np.stack(shapes)
    scale = np.linalg.norm(x, axis=0)
    k = null_space((x / np.where(scale > 0, scale, 1)).T).T
    functional_rank = n - len(k)
    k = _support(y, k, [base, *shapes])
    projected = np.stack([_project(k, shape) for shape in shapes])
    norms = np.linalg.norm(projected, axis=(1, 2))
    norms[norms == 0] = 1
    p = len(shapes)
    vectors = projected.reshape(p, -1).T / norms
    # Compare in normalized coordinates, then express the null directions
    # in the requested physical units.
    _, s, v = np.linalg.svd(vectors, full_matrices=len(vectors) < p)
    rank = int(np.count_nonzero(s > 16 * n * _EPS * (s[0] if s.size else 0)))
    null = v[rank:] / norms
    null /= np.linalg.norm(null, axis=1, keepdims=True)
    return VarianceDesign(
        tuple(components),
        tuple(units),
        _readonly(y),
        _readonly(x),
        _readonly(base),
        _readonly(shapes),
        functional_rank,
        rank,
        _readonly(k),
        _readonly(projected),
        _readonly(_project(k, base)),
        _readonly(null),
        _readonly(v[rank:]),
        _readonly(norms),
    )


def _remove(fixed, component, indices):
    """Require whole, separate source responses when selecting a term."""
    for source, effect in component.responses.items():
        if not effect.count_nonzero():
            continue
        full = fixed.pop(source, None)
        if full is None:
            raise ValueError("Repeated variance source")
        other = np.ones(full.shape[0], dtype=bool)
        other[indices] = False
        delta = full[indices] - effect
        if full[other].count_nonzero() or np.linalg.norm(
            delta.data
        ) > 32 * _EPS * np.linalg.norm(effect.data):
            raise ValueError("Cannot split a shared variance source")


def _variance_terms(terms):
    options = {"reading", "installation", "reading_multiplier", "serial_multiplier"}
    terms = tuple(terms)
    if (
        not terms
        or not set(terms) <= options
        or len(set(terms)) != len(terms)
        or {"reading", "reading_multiplier"} <= set(terms)
    ):
        raise ValueError("Select distinct, non-overlapping variance terms")
    return terms


def scintrex_variances(problem, *, terms=("reading", "installation")):
    """Select covariance contributions in a bound Scintrex design.

    Parameters
    ----------
    problem : RelativeDesign
        Individual calibrated readings with optional independent tie
        blocks. Use setup or equal weighting to bind with unknown
        native reading precision.
    terms : sequence of str, optional
        Select independent 'reading' and/or 'installation' variances
        in µGal². Alternatively select 'reading_multiplier' to retain
        heterogeneous reading precisions. 'serial_multiplier' scales
        the serial covariance from a dated record. Multipliers are
        dimensionless. Each term applies to all raw traverses.

    Returns
    -------
    VarianceDesign
        Coefficients keyed by (meter, configuration, duration in
        seconds, term). Each installation has one independent offset.
        Unselected uncertainties, including shared scales and height
        transfers, stay in the fixed covariance.

    Raises
    ------
    ValueError
        For unavailable or overlapping components, unresolved fixed
        uncertainty or mixed integration times on one traverse.

    Notes
    -----
    Selecting a variance replaces its original contribution. A reading
    variance assumes homogeneous scatter within the group. Select a
    multiplier to preserve the supplied ratios. A setup covariance
    remains common across all retained readings of that setup. Reduced
    observations carry fixed covariance only.

    Examples
    --------
    Use ``scintrex_variances(design).unresolved`` to inspect the
    selection in the Scintrex guide before attempting a variance fit.
    """
    terms = _variance_terms(terms)
    if not isinstance(problem, RelativeDesign) or not problem.traverses:
        raise ValueError("Bind individual Scintrex observations first")
    n = len(problem.table)
    fixed = problem.values.responses
    shapes = {}
    first = 0
    for item in problem.traverses:
        table = item.traverse.readings.table
        active = table.loc[table.accepted].sort_values("number")
        ix = active.index.to_numpy()
        idx = np.arange(first, first + len(ix))
        first += len(ix)
        if (
            not np.isfinite(table.dur).all()
            or table.dur.nunique() != 1
            or table.dur.iloc[0] <= 0
        ):
            raise ValueError("Use one positive integration duration per traverse")
        for term in terms:
            name = (
                item.traverse.meter,
                item.calibration.configuration,
                float(table.dur.iloc[0]),
                term,
            )
            if term == "installation":
                setup = active.setup.to_numpy()
                block = np.equal.outer(setup, setup).astype(float)
                if item.noise is not None:
                    _remove(fixed, item.noise.installation[ix], idx)
            else:
                if term == "serial_multiplier":
                    if item.noise is None or item.noise.record.decay is None:
                        raise ValueError("Need a dated serial noise assignment")
                    part = item.noise.serial[ix]
                else:
                    part = _reading_noise(item)[ix]
                _remove(fixed, part, idx)
                if term == "reading":
                    block = np.eye(len(ix))
                else:
                    block = part.covariance(part).m_as(u.uGal**2)
                    if not np.any(block):
                        raise ValueError("Cannot scale a zero contribution")
            shapes.setdefault(name, np.zeros((n, n)))[np.ix_(idx, idx)] = block
    base = np.zeros((n, n))
    for source, effect in fixed.items():
        if not source.known and effect.count_nonzero():
            raise ValueError(f"Unknown fixed uncertainty for {source.name}")
        base += (effect @ effect.T).toarray()
    parts = {
        k: q * u.uGal**2 if k[-1].endswith("_multiplier") else q
        for k, q in shapes.items()
    }
    return variance_design(
        problem.values.nominal, problem.matrix, parts, fixed=base * u.uGal**2
    )
