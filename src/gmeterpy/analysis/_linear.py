"""Small dense, full-rank projections with fixed input covariance."""

import numpy as np
from scipy import sparse
from scipy.linalg import solve_triangular
from thegeodesy.metrology import propagate


def projection(design, covariance):
    """GLS gain by Cholesky whitening and column-scaled SVD."""
    if not np.isfinite(design).all() or not np.isfinite(covariance).all():
        raise ValueError("Expected finite design and covariance")
    variances = np.diag(covariance)
    if np.any(variances <= 0):
        raise ValueError("Expected positive definite observation covariance")
    # Scale out heterogeneous observation units before testing numerical rank.
    std = np.sqrt(variances)
    spectrum = np.linalg.eigvalsh(covariance / std[:, None] / std)
    if spectrum[0] <= len(std) * np.finfo(float).eps * spectrum[-1]:
        raise ValueError("Expected positive definite observation covariance")
    lower = np.linalg.cholesky(covariance)
    weighted = solve_triangular(lower, design, lower=True)
    scale = np.linalg.norm(weighted, axis=0)
    scale[scale == 0] = 1
    left, singular, right = np.linalg.svd(weighted / scale, full_matrices=False)
    cutoff = max(design.shape) * np.finfo(float).eps * singular[0]
    rank = np.count_nonzero(singular > cutoff)
    if rank != design.shape[1]:
        raise ValueError(f"Design rank {rank} of {design.shape[1]}")
    white_gain = ((right.T / singular) @ left.T) / scale[:, None]
    return solve_triangular(lower.T, white_gain.T).T


def transform(matrix, values):
    """Apply a fixed linear map to nominal values and signed error responses."""
    return propagate(
        (matrix @ values.nominal.magnitude) * values.nominal.units,
        (values, sparse.csr_matrix(matrix)),
    )
