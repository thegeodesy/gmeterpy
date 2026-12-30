"""Gravity differences predicted by a vertical gravity profile."""

import itertools
from dataclasses import KW_ONLY, dataclass, field
from uuid import UUID, uuid4

import numpy as np


@dataclass(frozen=True)
class VerticalGravityProfile:
    """Describe a local polynomial profile of downward gravity.

    Parameters
    ----------
    coefficients : sequence of float
        Constant, linear and optional higher coefficients in ascending
        powers of height. Coefficient k has units µGal/m**k. The constant
        cancels in a transfer. Exclude run offsets from a floating fit.
    station : str
        Station name identifying the surveyed point.
    height_datum : str
        Local origin of the heights, positive upwards in metres.
    height_range : pair of float or None, optional
        Inclusive lower and upper observed heights in metres. None means
        that coverage is unknown.

    Raises
    ------
    ValueError
        For blank identifiers, nonfinite coefficients, a missing gradient
        or a nonfinite or unordered range.

    Examples
    --------
    Use the coefficients of a fit to relative gravity in µGal and heights
    in metres. A transfer upwards reduces gravity for this profile.

    >>> import pandas as pd
    >>> from gmeterpy.analysis import fit_gravity
    >>> from gmeterpy.models import VerticalGravityProfile
    >>> rows = pd.DataFrame(dict(level=[0., 0.5, 1.], g=[0., -150., -300.]))
    >>> fit = fit_gravity(rows, deg=1)
    >>> profile = VerticalGravityProfile(
    ...     (0., fit.params["a"]), station="A", height_datum="mark",
    ...     height_range=(0., 1.))
    >>> round(float(profile.difference(0.5, 1.0)), 3)
    -150.0
    """

    coefficients: tuple[float, ...]
    _: KW_ONLY
    station: str
    height_datum: str
    height_range: tuple[float, float] | None = None
    _source_id: UUID = field(
        default_factory=uuid4, init=False, repr=False, compare=False
    )

    def __post_init__(self):
        for name in ("station", "height_datum"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Expected a nonempty {name}")

        coefficients = tuple(float(c) for c in self.coefficients)
        if len(coefficients) < 2 or not np.isfinite(coefficients).all():
            raise ValueError("Expected finite constant and gradient coefficients")
        object.__setattr__(self, "coefficients", coefficients)

        if self.height_range is not None:
            low, high = map(float, self.height_range)
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError("Expected an increasing finite height range in metres")
            object.__setattr__(self, "height_range", (low, high))

    def curvature(self, height):
        """Evaluate the nominal curvature of downward gravity.

        Parameters
        ----------
        height : float or array_like
            Upward height in metres relative to the profile datum.

        Returns
        -------
        float or numpy.ndarray
            Derivative of order 2 in µGal/m², with the input shape.
            As with difference, coverage is unchecked.
        """
        return np.polynomial.Polynomial(self.coefficients).deriv(2)(height)

    def mean_gradient(self, source, target):
        """Evaluate the mean gradient of downward gravity over an interval.

        Parameters
        ----------
        source, target : float or array_like
            Distinct upward heights in metres, broadcastable to a common
            shape. Polynomial evaluation does not check survey coverage.

        Returns
        -------
        float or numpy.ndarray
            Gravity change divided by height change in µGal/m.

        Raises
        ------
        ValueError
            For nonfinite or coincident endpoints.
        """
        x, y = np.broadcast_arrays(np.asarray(source, float), np.asarray(target, float))
        if not np.isfinite([x, y]).all() or np.any(x == y):
            raise ValueError("Expected distinct finite heights")
        # Divided differences of powers avoid subtracting nearly equal values.
        result = self.coefficients[1] + np.zeros_like(x)
        factor = 1.0
        for order, coefficient in enumerate(self.coefficients[2:], 1):
            factor = x * factor + y**order
            result += coefficient * factor
        return result

    def gradient_range(self, lower, upper):
        """Find the minimum and maximum nominal gradient.

        Parameters
        ----------
        lower, upper : float
            Increasing height limits in metres. Coverage is unchecked.

        Returns
        -------
        tuple of float
            Minimum and maximum gradient in µGal/m, including interior
            stationary points.

        Raises
        ------
        ValueError
            For nonfinite or unordered limits.
        """
        if not np.isfinite([lower, upper]).all() or lower >= upper:
            raise ValueError("Expected increasing finite heights")
        roots = np.polynomial.Polynomial(self.coefficients).deriv(2).roots()
        heights = [
            lower,
            upper,
            *(r.real for r in roots if r.imag == 0 and lower < r.real < upper),
        ]
        values = self.gradient(heights)
        return float(values.min()), float(values.max())

    def max_secant_departure(self, lower, upper):
        """Locate the largest absolute departure from the endpoint chord.

        Parameters
        ----------
        lower, upper : float
            Increasing heights in metres. Coverage is unchecked.

        Returns
        -------
        departure, height : tuple of float
            Signed profile minus chord in µGal and its height in metres.
            A straight line returns zero at the midpoint.

        Raises
        ------
        ValueError
            For nonfinite or unordered limits.
        """
        if not np.isfinite([lower, upper]).all() or lower >= upper:
            raise ValueError("Expected increasing finite heights")
        midpoint = (lower + upper) / 2
        if len(self.coefficients) <= 3:
            return -float(self.curvature(midpoint)) * (upper - lower) ** 2 / 8, midpoint

        # Constant and linear terms cancel identically in profile minus chord.
        polynomial = np.polynomial.Polynomial((0.0, 0.0, *self.coefficients[2:]))
        slope = (polynomial(upper) - polynomial(lower)) / (upper - lower)
        roots = (polynomial.deriv() - slope).roots()
        heights = [
            midpoint,
            *(r.real for r in roots if r.imag == 0 and lower < r.real < upper),
        ]
        departures = (
            polynomial(heights)
            - polynomial(lower)
            - slope * (np.asarray(heights) - lower)
        )
        index = np.argmax(np.abs(departures))
        return float(departures[index]), float(heights[index])

    def gradient(self, height):
        """Evaluate the nominal gradient of downward gravity.

        Parameters
        ----------
        height : float or array_like
            Upward height in metres relative to the profile datum.

        Returns
        -------
        float or numpy.ndarray
            Derivative of order 1 in µGal/m, with the input shape.
            As with difference, coverage is unchecked.
        """
        return np.polynomial.Polynomial(self.coefficients).deriv(1)(height)

    def difference(self, source, target):
        """Return the signed gravity change between two levels.

        Parameters
        ----------
        source, target : float or array_like
            Broadcastable heights in metres above the same local datum.

        Returns
        -------
        float or numpy.ndarray
            Downward gravity at the target minus that at the source in
            µGal. This polynomial evaluation does not check coverage.
        """
        # Cancel the common offset before evaluation to retain small changes.
        polynomial = np.polynomial.Polynomial((0.0, *self.coefficients[1:]))
        return polynomial_vgg_correction(source, target, polynomial)


def polynomial_vgg_correction(h1, h2, p):
    """Predict the signed gravity change from height `h1` to height `h2`.

    Parameters
    ----------
    h1, h2 : float or numpy.ndarray
        Initial and target heights in the units and reference of the
        fitted profile. Array shapes must be broadcastable.
    p : callable
        Profile returning gravity for each height, such as a NumPy
        polynomial. Its constant term cancels.

    Returns
    -------
    float or numpy.ndarray
        Add this difference to gravity at `h1` to transfer it to `h2`.
        The result has the gravity units of `p` and the broadcast shape.

    Examples
    --------
    >>> import numpy as np
    >>> from gmeterpy.models import polynomial_vgg_correction
    >>> profile = np.poly1d([2.0, -300.0, 0.0])
    >>> float(polynomial_vgg_correction(0.5, 1.0, profile))
    -148.5
    """
    return p(h2) - p(h1)


def polynomial_vgg_correction_uncertainty(h1, h2, cov_params):
    """Propagate profile coefficient covariance to a gravity difference.

    Parameters
    ----------
    h1, h2 : float or numpy.ndarray
        Initial and target heights in the reference and units of the fit.
        Array shapes must be broadcastable.
    cov_params : pandas.DataFrame
        Square covariance matrix with matching row and column labels,
        ordered from the linear coefficient to the highest power of
        height. Exclude any constant terms and run offsets.

    Returns
    -------
    float or numpy.ndarray
        Standard uncertainty of the predicted change, in the gravity
        units of the fit. Each pair of heights is treated as exact.
        The calculation includes covariance between coefficients and
        excludes the uncertainty of the gravity observation itself.
    """
    # u = abs(h2 - h1) * np.sqrt(cov_params['a']['a'] +
    #              (h2 + h1) ** 2 * cov_params['b']['b'] +
    #                           2 * (h2 + h1) * cov_params['a']['b'])

    # https://en.wikipedia.org/wiki/Propagation_of_uncertainty
    a = {
        coeff: h2 ** (n + 1) - h1 ** (n + 1)
        for n, coeff in enumerate(cov_params.columns)
    }
    u = np.sum(
        [
            a[c1] * a[c2] * cov_params[c1][c2]
            for c1, c2 in itertools.product(cov_params.columns, repeat=2)
        ],
        axis=0,
    )
    return np.sqrt(u)
