#!/usr/bin/env python

import numpy as np


def _adjustment_inputs(A, L, W):
    """Keep observation vectors flat and legacy matrix columns two-dimensional."""
    L = np.asanyarray(L, dtype=float)
    # A NumPy matrix would turn a flat vector into a row during multiplication.
    as_array = np.asarray if L.ndim == 1 else np.asanyarray
    A = as_array(A, dtype=float)
    n, _ = A.shape
    if L.shape not in ((n,), (n, 1)):
        raise ValueError("Expected one observation per design row")

    W = np.eye(n) if W is None else as_array(W, dtype=float)
    if W.shape != (n, n):
        raise ValueError("Expected a square weight matrix in observation order")

    return A, L, W


def lstsqadj(A, L, W=None):
    """Adjust a full-rank linear observation system by weighted least squares.

    Parameters
    ----------
    A : numpy.ndarray, shape (n, k)
        Design matrix for ``n`` observations and ``k`` unknowns. The columns
        must be independent and ``n > k`` to estimate the variance.
    L : numpy.ndarray, shape (n,) or (n, 1)
        Observations in design row order. A column produces column
        estimates and residuals. NumPy matrix columns are also accepted.
    W : numpy.ndarray, shape (n, n), optional
        Symmetric positive definite relative weight matrix. By default
        the observations are independent and equally weighted.

    Returns
    -------
    x : numpy.ndarray
        Estimates in design column order, with shape (k,) or (k, 1).
    rs : numpy.ndarray
        Residual sums returned by NumPy for the square normal system.
        This array is empty for a square system.
    rank : int
        Numerical rank of the normal matrix.
    v : numpy.ndarray
        Fitted minus observed values, in the shape and units of `L`.
    s0 : float
        Standard deviation of unit weight using ``n - k`` degrees of freedom.
    Cxx : numpy.ndarray, shape (k, k)
        Covariance of the estimates, equal to the inverse normal matrix
        scaled by the estimated variance of unit weight.

    Raises
    ------
    ValueError
        If the input shapes disagree or there are no residual degrees of freedom.
    numpy.linalg.LinAlgError
        If the normal matrix cannot be inverted or the solve fails.

    Examples
    --------
    >>> import numpy as np
    >>> from gmeterpy.analysis import lstsqadj
    >>> x, _, _, v, s0, cov = lstsqadj(np.ones((3, 1)), np.array([1., 2., 3.]))
    >>> round(x.item(), 3), round(s0, 3), round(cov.item(), 3)
    (2.0, 1.0, 0.333)
    """
    A, L, W = _adjustment_inputs(A, L, W)
    n, k = A.shape
    if n <= k:
        raise ValueError("Expected positive residual degrees of freedom")

    N = A.T @ W @ A
    b = A.T @ W @ L
    x, rs, rank, _sv = np.linalg.lstsq(N, b)

    v = A @ x - L
    s0 = np.sqrt(v.T @ W @ v / (n - k)).item()
    Cxx = s0**2 * np.linalg.inv(N)

    return x, rs, rank, v, s0, Cxx


def lstsqadj_free_datum(A, L, S, W=None):
    """Adjust a network with one undetermined datum using a null-space constraint.

    Parameters
    ----------
    A : numpy.ndarray, shape (n, k)
        Design matrix of rank ``k - 1``. There must be more observations
        than independent unknowns.
    L : numpy.ndarray, shape (n,) or (n, 1)
        Observations in design row order, including directed differences
        with signs consistent with the corresponding rows of `A`.
    S : numpy.ndarray, shape (k,) or (k, 1)
        Vector spanning the null space of `A`. The constraint is
        ``S.T @ x = 0``. For a connected network of gravity differences,
        a column of ones fixes the mean to zero.
    W : numpy.ndarray, shape (n, n), optional
        Symmetric positive definite relative weights. The default is
        the identity matrix.

    Returns
    -------
    x : numpy.ndarray
        Estimates in the chosen datum, with shape (k,) or (k, 1).
    rs : numpy.ndarray
        Empty residual sums from solving the square augmented normal system.
    rank : int
        Numerical rank of the normal matrix after adding the datum term.
    v : numpy.ndarray
        Fitted minus observed values, in the shape and units of `L`.
    s0 : float
        Standard deviation of unit weight using ``n + 1 - k`` degrees of freedom.
    Cxx : numpy.ndarray, shape (k, k)
        Estimated variance of unit weight times the pseudoinverse of the
        original normal matrix. The datum supplies no additional precision.

    Raises
    ------
    ValueError
        If the input shapes disagree or there are no residual degrees of freedom.
    numpy.linalg.LinAlgError
        If the solve or pseudoinverse fails to converge.

    Examples
    --------
    >>> import numpy as np
    >>> from gmeterpy.analysis import lstsqadj_free_datum
    >>> A = np.array([[-1., 1.]] * 3)
    >>> x, *_ = lstsqadj_free_datum(A, np.array([1., 2., 3.]), np.ones(2))
    >>> x.round(3).tolist()
    [-1.0, 1.0]
    """
    A, L, W = _adjustment_inputs(A, L, W)
    n, k = A.shape
    if n + 1 <= k:
        raise ValueError("Expected positive residual degrees of freedom")
    if np.shape(S) not in ((k,), (k, 1)):
        raise ValueError("Expected one datum vector in design column order")

    N = A.T @ W @ A
    b = A.T @ W @ L
    x, rs, rank, _sv = np.linalg.lstsq(N + np.outer(S, S), b)

    v = A @ x - L
    s0 = np.sqrt(v.T @ W @ v / (n + 1 - k)).item()
    Cxx = s0**2 * np.linalg.pinv(N)

    return x, rs, rank, v, s0, Cxx
