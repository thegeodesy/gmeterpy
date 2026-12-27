"""Sparse first-order sensitivities and covariance, in the stated units."""

from dataclasses import dataclass, field
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
from astropy import units as u
from scipy import sparse


@dataclass(frozen=True)
class Source:
    """Identify one scalar source or an ordered basis of independent errors.

    Parameters
    ----------
    name : str
        Nonempty label for reports. Equal labels do not imply shared errors.
    known : bool
        True for standardized errors, False for unresolved derivatives.
    key : UUID or tuple, optional
        Fresh UUID by default. Reuse a key only for the same ordered basis.
        A scoped key is (collection UUID, name) with an optional Boolean
        flag distinguishing two roles of the same name.

    Raises
    ------
    ValueError
        If the label, status or source identity is invalid.
    """

    name: str
    known: bool
    key: UUID | tuple = field(default_factory=uuid4)

    def __post_init__(self):
        if not (
            isinstance(self.key, UUID)
            or (
                isinstance(self.key, tuple)
                and len(self.key) in (2, 3)
                and isinstance(self.key[0], UUID)
                and isinstance(self.key[1], str)
                and self.key[1] == self.name
                and (len(self.key) == 2 or isinstance(self.key[2], bool))
            )
        ):
            raise ValueError("Invalid source identity")
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or not isinstance(self.known, bool)
        ):
            raise ValueError("Invalid source definition")


def _values(value, unit):
    if isinstance(value, u.Quantity):
        value = value.to_value(unit)
    if np.iscomplexobj(value) or np.any(getattr(value, "mask", False)):
        raise ValueError("Expected unmasked real values")
    values = np.asarray(value, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Expected finite values")
    return values


def _factor(covariance, size):
    """Factor a finite covariance, allowing roundoff at a zero eigenvalue."""
    if covariance.shape != (size, size):
        raise ValueError("Expected one covariance row and column per element")
    scale = np.max(np.abs(covariance))
    tol = size * np.finfo(float).eps * scale * 8
    if (
        np.any(np.diag(covariance) < 0)
        or np.max(np.abs(covariance - covariance.T)) > tol
    ):
        raise ValueError("Expected a symmetric covariance with nonnegative variances")
    values, vectors = np.linalg.eigh((covariance + covariance.T) / 2)
    if values.min() < -tol:
        raise ValueError("Covariance must be positive semidefinite")
    return sparse.csr_matrix(vectors * np.sqrt(np.maximum(0, values)))


def _check_sources(quantities):
    """Do not silently combine incompatible independently restored sources."""
    definitions = {}
    for quantity in quantities:
        for source, matrix in quantity._effects.items():
            definition = (source.name, source.known, matrix.shape[1])
            if definitions.setdefault(source.key, definition) != definition:
                raise ValueError(f"Conflicting definition for source {source.name}")


def _nominal(value):
    if not isinstance(value, u.Quantity) or value.ndim > 1 or not value.size:
        raise ValueError("Expected a scalar or nonempty vector with units")
    _values(value, value.unit)
    return value


def _matrix(value, rows, columns=None):
    if isinstance(value, u.Quantity) or np.iscomplexobj(value):
        raise TypeError("Expected a real numerical response matrix")
    if np.any(getattr(value, "mask", False)):
        raise ValueError("Expected unmasked responses")
    if np.ndim(value) != 2:
        raise ValueError("Expected a two-dimensional response matrix")
    matrix = sparse.csr_matrix(value, dtype=float, copy=True)
    matrix.check_format(full_check=True)
    if (
        matrix.shape[0] != rows
        or not matrix.shape[1]
        or (columns is not None and matrix.shape[1] != columns)
        or not np.isfinite(matrix.data).all()
    ):
        raise ValueError("Invalid dimensions or nonfinite response matrix")
    return matrix


def propagate(nominal, *paths):
    """Propagate signed input responses through a fixed linearization.

    Parameters
    ----------
    nominal : astropy.units.Quantity
        Scalar or vector result evaluated at the nominal inputs.
    *paths : pairs of Quantity and matrix
        Each numerical Jacobian has shape (output size, input size), in
        output units per input unit. Repeated inputs are allowed. Supply
        dense arrays or real sparse matrices in observation order.

    Returns
    -------
    Quantity
        First-order result with the original source identities. Signed
        paths from one source add before covariance is evaluated.

    Raises
    ------
    TypeError, ValueError
        For invalid dimensions, nonfinite entries or conflicting sources.

    Examples
    --------
    >>> from astropy import units as u
    >>> from gmeterpy.uncertainty import Quantity, propagate
    >>> x = Quantity([1, 4] * u.m, uncertainty=[3, 4])
    >>> change = propagate(3 * u.m, (x, [[-1, 1]]))
    >>> float(change.uncertainty.std.value)
    5.0
    """
    nominal = _nominal(nominal)
    if any(not isinstance(q, Quantity) for q, _ in paths):
        raise TypeError("Each path requires a Quantity")
    _check_sources(quantity for quantity, _ in paths)

    effects = {}
    for quantity, derivative in paths:
        derivative = _matrix(derivative, nominal.size, quantity._value.size)
        for source, matrix in quantity._effects.items():
            response = derivative @ matrix
            if source in effects:
                response = effects[source] + response
            effects[source] = response.tocsr()
    return Quantity._from(nominal, effects)


def _elementwise(quantity, derivative, size):
    """Map a shared scalar or corresponding vector elements to each output."""
    values = np.broadcast_to(derivative, (size,))
    if quantity._value.size == 1:
        return quantity, sparse.csr_matrix(values[:, None])
    return quantity, sparse.diags(values, format="csr")


@dataclass(frozen=True, init=False, eq=False, repr=False)
class Quantity:
    """A scalar or vector with traceable first-order standard uncertainty.

    Parameters
    ----------
    value : astropy.units.Quantity or array_like
        Finite scalar or nonempty one-dimensional vector. Bare values are
        dimensionless. Reusing one quantity preserves its source identity.
    uncertainty : float, array_like or astropy.units.Quantity, optional
        Nonnegative standard uncertainty in the input unit. A scalar
        broadcast over a vector specifies independent errors of equal size.
        For one common error, add a scalar quantity to the vector instead.
    covariance : array_like or astropy.units.Quantity, optional
        Positive semidefinite covariance of shape (n, n), in the squared
        input unit. Supply either covariance or uncertainty. Omitting both
        marks the uncertainty unknown. Use `exact` for known constants.
    name : str, optional
        Label for budget reports. Identical labels on separate inputs do
        not introduce correlation.

    Raises
    ------
    ValueError
        If the input shape, units or uncertainty specification is invalid.

    Notes
    -----
    Arithmetic with ordinary numbers or Astropy quantities treats them as
    exact. Propagation uses the first-order law of covariance propagation
    (JCGM 102:2011, section 6). It conditions on the supplied measurement
    model. No probability distribution or coverage factor is assumed.

    Examples
    --------
    >>> from astropy import units as u
    >>> from gmeterpy.uncertainty import Quantity
    >>> readings = Quantity([10, 12] * u.uGal, uncertainty=1)
    >>> offset = Quantity(0 * u.uGal, name="calibration")
    >>> corrected = readings + offset
    >>> corrected.mean().uncertainty.missing
    ('calibration',)
    >>> delta = corrected[1] - corrected[0]
    >>> round(float(delta.uncertainty.std.value), 6)
    1.414214
    """

    _value: u.Quantity
    _effects: dict

    def __init__(self, value, *, uncertainty=None, covariance=None, name="input"):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Expected a nonempty source name")
        if covariance is not None and uncertainty is not None:
            raise ValueError("Specify either covariance or standard uncertainty")
        unit = getattr(value, "unit", u.one)
        values = _values(value, unit)
        if values.ndim > 1 or not values.size:
            raise ValueError("Expected a scalar or a nonempty vector")

        known = uncertainty is not None or covariance is not None
        if covariance is not None:
            matrix = _factor(_values(covariance, unit**2), values.size)
        else:
            std = _values(uncertainty if known else 1.0, unit)
            if np.any(std < 0):
                raise ValueError("Standard uncertainties must be nonnegative")
            diagonal = np.broadcast_to(std, values.shape).reshape(-1)
            matrix = sparse.diags(diagonal, format="csr")

        effects = {Source(name, known): matrix} if matrix.nnz else {}
        object.__setattr__(self, "_value", values * unit)
        object.__setattr__(self, "_effects", effects)

    @classmethod
    def _from(cls, value, effects):
        if not np.isfinite(value.value).all() or any(
            not np.isfinite(response.data).all() for response in effects.values()
        ):
            raise ValueError(
                "Nonfinite value or sensitivity in uncertainty propagation"
            )
        obj = object.__new__(cls)
        object.__setattr__(obj, "_value", value.copy())
        object.__setattr__(obj, "_effects", effects)
        return obj

    @property
    def responses(self):
        """Detached signed responses keyed by source in budget order.

        Each CSR matrix has one row per output in its nominal unit.
        Columns index the original source basis, including unresolved
        directions. Mutating the returned mapping or matrices is safe.
        """
        return {s: matrix.copy() for s, matrix in self._effects.items()}

    @classmethod
    def from_responses(cls, nominal, responses):
        """Construct a measurement in an explicitly identified error basis.

        Parameters
        ----------
        nominal : astropy.units.Quantity
            Finite scalar or nonempty vector with its physical unit.
        responses : mapping of Source to matrix
            Signed responses in the nominal unit. Each dense or sparse
            matrix has one row per value and one column per independent
            source direction. Known responses include standard uncertainty.
            For unknown sources give the unscaled derivatives.

        Returns
        -------
        Quantity
            Detached measurement retaining the order and identity of
            every source. An empty mapping declares an exact value.

        Raises
        ------
        TypeError, ValueError
            For missing units, invalid matrices or repeated identities.
        """
        nominal = _nominal(nominal)
        effects = {}
        keys = set()
        for source, response in responses.items():
            if not isinstance(source, Source):
                raise TypeError("Expected a Source")
            if source.key in keys:
                raise ValueError("Duplicate uncertainty source")
            keys.add(source.key)
            matrix = _matrix(response, nominal.size)
            if (
                not matrix.has_canonical_format
                and not matrix.sorted_indices().has_canonical_format
            ):
                matrix.sum_duplicates()
            effects[source] = matrix
        return cls._from(nominal, effects)

    def with_nominal(self, value):
        """Replace the estimate after a fit without changing its error model.

        Parameters
        ----------
        value : astropy.units.Quantity
            Finite replacement with the same shape and compatible units.

        Returns
        -------
        Quantity
            New estimate in the original unit with unchanged signed responses.

        Raises
        ------
        ValueError
            If the shape or physical dimension changes.
        """
        value = _nominal(value).to(self._value.unit)
        if value.shape != self._value.shape:
            raise ValueError("Replacement must have the original shape")
        return self._from(value, self._effects)

    @classmethod
    def stack(cls, quantities):
        """Collect related scalar measurements without losing shared sources.

        Parameters
        ----------
        quantities : iterable of Quantity
            One or more scalars of compatible physical dimensions.

        Returns
        -------
        Quantity
            Vector of shape (n,) in input order and in the first scalar's
            unit. Each row retains its signed responses, including unknown
            terms, in the original source basis.

        Raises
        ------
        TypeError, ValueError
            For non-quantities, an empty sequence, nonscalar values,
            incompatible units or conflicting definitions of a source.

        Notes
        -----
        Each source has one sparse row pointer per result. For a long
        series of independent readings construct one vector quantity
        directly, with a vector of standard uncertainties.

        Examples
        --------
        >>> from astropy import units as u
        >>> from gmeterpy import Quantity
        >>> zero = Quantity(0*u.mm, uncertainty=0.5)
        >>> values = Quantity.stack([zero + 1*u.mm, zero + 2*u.mm])
        >>> float((values[1] - values[0]).uncertainty.std.value)
        0.0
        """
        items = tuple(quantities)
        if not items:
            raise ValueError("Expected at least one quantity")
        if any(not isinstance(item, cls) for item in items):
            raise TypeError("Expected gmeterpy quantities")
        if any(not item._value.isscalar for item in items):
            raise ValueError("Expected scalar quantities")
        _check_sources(items)

        unit = items[0]._value.unit
        rows = [item if item._value.unit == unit else item.to(unit) for item in items]
        nominal = np.array([row._value.value for row in rows]) * unit
        # Collect only populated source blocks. Each scalar contributes
        # one row, retaining the original order within its sparse basis.
        blocks = {}
        for i, row in enumerate(rows):
            for source, matrix in row._effects.items():
                blocks.setdefault(source, []).append((i, matrix.tocsr()))
        effects = {}
        for source, parts in blocks.items():
            counts = np.zeros(len(rows) + 1, dtype=np.int64)
            for i, matrix in parts:
                counts[i + 1] = matrix.nnz
            data = np.concatenate([m.data for _, m in parts])
            indices = np.concatenate([m.indices for _, m in parts])
            effects[source] = sparse.csr_matrix(
                (data, indices, counts.cumsum()),
                shape=(len(rows), parts[0][1].shape[1]),
            )
        return cls._from(nominal, effects)

    @classmethod
    def exact(cls, value):
        """Return a constant with explicitly zero uncertainty in the given unit."""
        if isinstance(value, u.UnitBase):
            value = 1 * value
        return cls(value, uncertainty=0)

    @property
    def nominal(self):
        """An independent copy of the scalar or vector as an Astropy quantity."""
        return self._value.copy()

    @property
    def uncertainty(self):
        """The budget of signed source responses for this result."""
        return UncertaintyBudget(self)

    def to(self, unit):
        """Convert the nominal value and every sensitivity to a compatible unit."""
        factor = self._value.unit.to(unit)
        return self._from(
            self._value.to(unit), {s: m * factor for s, m in self._effects.items()}
        )

    def __getitem__(self, key):
        value = self._value[key]
        indices = np.atleast_1d(np.arange(self._value.size)[key])
        if value.ndim > 1 or not value.size:
            raise ValueError("Expected a scalar or nonempty vector selection")
        return self._from(value, {s: m[indices] for s, m in self._effects.items()})

    def _binary(self, other, op):
        other = other if isinstance(other, Quantity) else Quantity.exact(other)
        x, y = self._value, other._value
        if op in ("+", "-"):
            factor = y.unit.to(x.unit)
            result = x + y if op == "+" else x - y
            dx, dy = 1.0, factor if op == "+" else -factor
        elif op == "*":
            result, dx, dy = x * y, y.value, x.value
        else:
            if np.any(y.value == 0):
                raise ZeroDivisionError("Cannot divide by a zero nominal value")
            result, dx, dy = x / y, 1 / y.value, -x.value / y.value**2
        return propagate(
            result,
            _elementwise(self, dx, result.size),
            _elementwise(other, dy, result.size),
        )

    def __add__(self, other):
        return self._binary(other, "+")

    __radd__ = __add__

    def __sub__(self, other):
        return self._binary(other, "-")

    def __rsub__(self, other):
        return -self + other

    def __neg__(self):
        return self * -1

    def __mul__(self, other):
        return self._binary(other, "*")

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._binary(other, "/")

    def __rtruediv__(self, other):
        return Quantity.exact(other) / self

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        # Astropy and NumPy left operands should use the same propagation
        # as Python scalars without converting the trace to an object array.
        operations = {np.add: "+", np.subtract: "-", np.multiply: "*", np.divide: "/"}
        if method != "__call__" or kwargs or ufunc not in operations:
            return NotImplemented
        left, right = inputs
        if not isinstance(left, Quantity):
            left = Quantity.exact(left)
        return left._binary(right, operations[ufunc])

    def mean(self):
        """Arithmetic mean retaining the covariance induced by shared inputs."""
        weights = np.full((1, self._value.size), 1 / self._value.size)
        return propagate(self._value.mean(), (self, sparse.csr_matrix(weights)))

    def covariance(self, other, *, known_only: bool = False):
        """Return the cross-covariance from common sources.

        Parameters
        ----------
        other : Quantity
            Second scalar or vector, with arbitrary compatible source history.
        known_only : bool, optional
            If True, return only the covariance from evaluated sources.
            The default requires all shared contributions to be known.

        Returns
        -------
        astropy.units.Quantity
            Dense covariance in the product of both units. Axes follow
            the first and second inputs. Scalar inputs have no axis.

        Raises
        ------
        ValueError
            If a shared source with an unknown uncertainty contributes to
            both results and `known_only` is False.
        """
        if not isinstance(known_only, bool):
            raise TypeError("Expected Boolean known_only")
        _check_sources((self, other))
        out = np.zeros((self._value.size, other._value.size))
        for source, a in self._effects.items():
            if source not in other._effects:
                continue
            b = other._effects[source]
            if not source.known:
                if known_only:
                    continue
                # Distinct unresolved elements may have unequal variances.
                # Opposite coefficients cannot cancel between elements.
                if np.intersect1d(a.nonzero()[1], b.nonzero()[1]).size:
                    raise ValueError(f"Unknown covariance from {source.name}")
                continue
            out += (a @ b.T).toarray()
        return out.reshape(self._value.shape + other._value.shape) * (
            self._value.unit * other._value.unit
        )


@dataclass(frozen=True)
class UncertaintyBudget:
    """Contributions to the first-order standard uncertainty of a quantity.

    Parameters
    ----------
    quantity : Quantity
        Result whose uncertainty is evaluated. Statistical errors estimated
        separately from the scatter of the data are excluded.
    """

    quantity: Quantity

    @property
    def missing(self):
        """Names of unresolved sources with nonzero response, in source order."""
        return tuple(
            s.name
            for s, m in self.quantity._effects.items()
            if not s.known and m.count_nonzero()
        )

    @property
    def known_std(self):
        """Standard uncertainty from known sources only, in the nominal unit."""
        value = self.quantity._value
        variance = np.zeros(value.size)
        for source, matrix in self.quantity._effects.items():
            if source.known:
                variance += np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
        return np.sqrt(variance).reshape(value.shape) * value.unit

    @property
    def std(self):
        """Combined standard uncertainty. Raise ValueError for an incomplete budget."""
        if self.missing:
            raise ValueError(
                f"Missing standard uncertainties: {', '.join(self.missing)}"
            )
        return self.known_std

    def table(self):
        """Explain a scalar result by independent source or correlated block.

        Returns
        -------
        pandas.DataFrame
            One row per source. ``signed`` gives the effect of a positive
            one-standard-deviation input for a scalar source. ``std`` gives
            its magnitude or the joint contribution of a vector block.
            Both use the stated output unit. Missing magnitudes and signs
            without a single scalar direction are left blank.

        Raises
        ------
        ValueError
            If the quantity is a vector. Select a single element first.
        """
        if not self.quantity._value.isscalar:
            raise ValueError("Select a scalar for a budget table")
        rows = []
        for source, response in self.quantity._effects.items():
            missing = not source.known and bool(response.count_nonzero())
            std = np.nan if missing else np.linalg.norm(response.data)
            signed = (
                response[0, 0] if not missing and response.shape[1] == 1 else np.nan
            )
            rows.append(
                (source.name, str(self.quantity._value.unit), signed, std, missing)
            )
        return pd.DataFrame(
            rows, columns=["source", "unit", "signed", "std", "missing"]
        )
