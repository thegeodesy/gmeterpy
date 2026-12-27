"""Values and provenance exchanged between predictors and observation tables."""

from copy import deepcopy
from dataclasses import dataclass, field

from thegeodesy import u


@dataclass(frozen=True, eq=False)
class Measurement:
    """A physical quantity with the provenance of a measurement or prediction.

    Parameters
    ----------
    quantity : pint.Quantity
        Scalar or array with its original units. Use this field for unit
        conversion and arithmetic. A signed correction is added to gravity.
    metadata : dict, optional
        Source information for the whole quantity, such as a station, model
        version or checksums. Defaults to an empty mapping. Both fields are
        copied on input. Changing the copies leaves the original inputs intact.

    Raises
    ------
    TypeError
        If the quantity is not from the shared unit registry or metadata is
        not a dictionary.

    Notes
    -----
    Metadata describes the supplied values. Arithmetic has no implicit
    provenance propagation. Supply an explicit new measurement when the
    result of an operation has its own source information.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from gmeterpy.models import Measurement
    >>> bias = Measurement(20 * u.nm / u.s**2, {"source": "certificate"})
    >>> round(float(bias.quantity.m_as(u.uGal)), 6)
    2.0
    >>> bias.metadata["source"]
    'certificate'
    """

    quantity: u.Quantity
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.quantity, u.Quantity):
            raise TypeError(
                "Expected a physical quantity from the shared unit registry"
            )
        if not isinstance(self.metadata, dict):
            raise TypeError("Expected a metadata dictionary")
        object.__setattr__(self, "quantity", self.quantity.copy())
        object.__setattr__(self, "metadata", deepcopy(self.metadata))
