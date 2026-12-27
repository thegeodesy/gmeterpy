"""Detached first-order responses for restoring related measurements."""

from contextlib import contextmanager
from dataclasses import dataclass
from uuid import UUID

import numpy as np
from astropy import units as u
from scipy import sparse

from .quantity import Quantity, _Source


@dataclass(frozen=True, eq=False)
class SourceEffect:
    """Signed response to one scalar source or independent vector of errors.

    Attributes
    ----------
    key : UUID or tuple
        Source identity. A scoped key contains the UUID of a measurement
        collection, input name and optional correction flag.
    name : str
        Human-readable label. Several independent sources may have this label.
    known : bool
        True for a response to a unit standard deviation. False retains a
        derivative for an unresolved source, including its sign.
    width : int
        Number of independent directions in the original source basis.
    data, indices, indptr : ndarray
        Compressed sparse row values, column indices and row offsets.
        Each output element has one row, in the nominal unit. The columns
        keep their original meaning across subsets and permutations.
    """

    key: UUID | tuple
    name: str
    known: bool
    width: int
    data: np.ndarray
    indices: np.ndarray
    indptr: np.ndarray

    @classmethod
    def _capture(cls, source, matrix):
        response = matrix.tocsr(copy=True)
        # Products often emit unsorted indices. Their order determines
        # the floating-point summation order of a restored budget.
        if (
            not response.has_canonical_format
            and not response.sorted_indices().has_canonical_format
        ):
            response.sum_duplicates()
        return cls(
            source.key,
            source.name,
            source.known,
            response.shape[1],
            response.data,
            response.indices,
            response.indptr,
        )

    def _matrix(self, rows):
        """Check the structure before passing external arrays to SciPy."""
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
            or type(self.width) is not int
            or self.width < 1
        ):
            raise ValueError("Invalid source definition")
        values, columns, offsets = self.data, self.indices, self.indptr
        if (
            any(
                not isinstance(a, np.ndarray) or a.ndim != 1
                for a in (values, columns, offsets)
            )
            or values.dtype.kind != "f"
            or not np.isfinite(values).all()
            or columns.dtype.kind != "i"
            or offsets.dtype.kind != "i"
            or len(offsets) != rows + 1
            or len(values) != len(columns)
            or offsets[0] != 0
            or offsets[-1] != len(values)
            or np.any(offsets[1:] < offsets[:-1])
            or np.any(columns < 0)
            or np.any(columns >= self.width)
        ):
            raise ValueError(f"Invalid sparse response for {self.name}")
        matrix = sparse.csr_matrix(
            (values, columns, offsets), shape=(rows, self.width), copy=True
        )
        if (
            not matrix.has_canonical_format
            and not matrix.sorted_indices().has_canonical_format
        ):
            raise ValueError(f"Duplicate columns for {self.name}")
        return matrix


class SourceRegistry:
    """Check the consistency of source definitions across related restores.

    Use a single registry for a group of independently captured quantities.
    A source retains its identity even without a registry. The registry
    detects conflicting labels, uncertainty status and basis dimensions
    before accepting a second definition. Signed responses may differ
    between observations. Failed restores leave the registry unchanged.
    """

    def __init__(self):
        self._definitions = {}

    def _register(self, effect):
        definition = (effect.name, effect.known, effect.width)
        if self._definitions.setdefault(effect.key, definition) != definition:
            raise ValueError(f"Conflicting definition for source {effect.name}")

    @contextmanager
    def _transaction(self):
        staged = SourceRegistry()
        staged._definitions = self._definitions.copy()
        yield staged
        self._definitions = staged._definitions


@dataclass(frozen=True, eq=False)
class QuantityState:
    """Nominal quantity and the original signed response to every source.

    Attributes
    ----------
    nominal : astropy.units.Quantity
        Scalar or nonempty vector, including its physical unit.
    effects : tuple of SourceEffect
        One sparse response per source in budget order. An exact value
        has no effects. An unknown contribution can cancel in a difference.

    Examples
    --------
    Restore two measurements independently. Their shared calibration
    contributes 0.36 mm² to the covariance and cancels from the difference.

    >>> from astropy import units as u
    >>> from gmeterpy import Quantity
    >>> from gmeterpy.uncertainty import QuantityState, SourceRegistry
    >>> zero = Quantity(0*u.mm, uncertainty=0.6, name="common zero")
    >>> a = QuantityState.capture(Quantity(10*u.mm, uncertainty=0.8) + zero)
    >>> b = QuantityState.capture(Quantity(11*u.mm, uncertainty=0.8) + zero)
    >>> sources = SourceRegistry()
    >>> second, first = b.restore(sources), a.restore(sources)
    >>> float(first.covariance(second).value)
    0.36
    >>> round(float((second - first).uncertainty.std.value), 6)
    1.131371
    """

    nominal: u.Quantity
    effects: tuple[SourceEffect, ...]

    @classmethod
    def capture(cls, quantity: Quantity) -> "QuantityState":
        """Copy the nominal value and sparse effects without forming covariance.

        Parameters
        ----------
        quantity : gmeterpy.Quantity
            Scalar or vector with known, unknown or exact inputs.

        Returns
        -------
        QuantityState
            Detached arrays and source identities. Keeping the original
            basis preserves correlations across separate captures.

        Raises
        ------
        TypeError
            If the input does not carry a gMeterPy uncertainty model.
        """
        if not isinstance(quantity, Quantity):
            raise TypeError("Expected a gmeterpy.Quantity")
        return cls(
            quantity.nominal,
            tuple(SourceEffect._capture(s, a) for s, a in quantity._effects.items()),
        )

    def restore(self, sources: SourceRegistry | None = None) -> Quantity:
        """Restore the quantity and its dependence on other measurements.

        Parameters
        ----------
        sources : SourceRegistry, optional
            Validate and record source definitions in this registry on
            success. The default validates this record independently.

        Returns
        -------
        gmeterpy.Quantity
            Independent arrays with the original units and source keys.
            No new uncertainty components are introduced.

        Raises
        ------
        TypeError, ValueError
            For malformed nominal data, duplicate sources, invalid sparse
            responses or inconsistent definitions.
        """
        if sources is None:
            sources = SourceRegistry()
        if not isinstance(sources, SourceRegistry):
            raise TypeError("Expected a SourceRegistry")
        value = self.nominal
        if (
            not isinstance(value, u.Quantity)
            or value.ndim > 1
            or not value.size
            or value.dtype.kind not in "fiu"
            or not np.isfinite(value.value).all()
            or np.any(getattr(value, "mask", False))
        ):
            raise ValueError("Expected a finite scalar or vector with units")
        responses = {}
        keys = set()
        with sources._transaction() as staged:
            for effect in self.effects:
                if not isinstance(effect, SourceEffect):
                    raise TypeError("Expected a SourceEffect")
                matrix = effect._matrix(value.size)
                if effect.key in keys:
                    raise ValueError("Duplicate uncertainty source")
                keys.add(effect.key)
                staged._register(effect)
                source = _Source(effect.name, effect.known, effect.key)
                responses[source] = matrix
            return Quantity._from(value, responses)
