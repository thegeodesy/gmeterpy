"""Apply linear maps to measurements and their signed source effects."""

from scipy import sparse
from thegeodesy.metrology import propagate


def transform(matrix, values):
    """Apply a fixed linear map to nominal values and signed error responses."""
    return propagate(
        (matrix @ values.nominal.magnitude) * values.nominal.units,
        (values, sparse.csr_matrix(matrix)),
    )
