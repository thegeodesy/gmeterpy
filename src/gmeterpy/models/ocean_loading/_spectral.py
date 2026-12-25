"""Finite spherical harmonic synthesis of the global ocean loading response.

For complex heights z_i and cell areas w_i in fractions of the sphere,
the degree-n height at s is (2n+1) sum_i w_i z_i P_n(s · u_i), by the
spherical harmonic addition theorem (NIST DLMF 14.30.9). Apply the surface
multipliers from Sulzbach et al. (2022), Eq. 8, before summing the degrees.

For a single station we can transpose this linear calculation. Synthesize
the real station weights once in longitude orders and apply them to both
quadratures of every constituent. This avoids storing a separate triangular
array of global coefficients for every wave.
"""

from numbers import Integral

import numpy as np
from astropy import units as u
from scipy.fft import irfft

from ._response import gravity_response


def _longitude_count(longitude):
    """Count distinct meridians on a regular global grid in radians."""
    repeated = np.isclose(longitude[-1] - longitude[0], 2 * np.pi)
    return longitude.size - int(repeated)


def spectral_response(grids, degree):
    """Choose one resolved band for every grid, including optional RE14."""
    if not isinstance(degree, Integral) or isinstance(degree, bool):
        raise TypeError("Expected an integer spherical harmonic degree")
    if degree < 0:
        raise ValueError("Spherical harmonic degree must be nonnegative")

    for grid in grids:
        # Both sine and cosine orders are required. At the longitude
        # Nyquist frequency the samples cannot distinguish them.
        count = _longitude_count(np.deg2rad(grid.longitude))
        limit = min(grid.latitude.size - 1, (count - 1) // 2)
        if degree > limit:
            waves = ", ".join(grid.waves)
            raise ValueError(
                f"Spherical harmonic degree {degree} exceeds {limit} for the {waves} grid"
            )

    return gravity_response(int(degree))


def _orders(latitude, station_latitude, coefficients):
    """Sum degrees by Clenshaw recurrence in the longitude Fourier basis.

    At each latitude, cos(angular distance) = a + 2 b cos(delta_lon).
    Multiplying by this expression couples order m to m-1 and m+1.
    The real even series has equal coefficients for negative and positive
    orders, so only nonnegative orders and one zero padding row are needed.
    """
    a = np.sin(station_latitude) * np.sin(latitude)
    b = 0.5 * np.cos(station_latitude) * np.cos(latitude)
    degree = len(coefficients) - 1
    shape = (degree + 2, latitude.size)
    next_term = np.zeros(shape)
    next_term[0] = coefficients[degree]
    result = np.zeros(shape)
    product = np.empty(shape)

    for n in range(degree - 1, -1, -1):
        order = degree - n
        active = slice(0, order + 1)

        # Multiply the next term by cos(angular distance). For order
        # zero both adjacent coefficients equal the order-one value.
        product[1 : order + 1] = next_term[:order]
        product[0] = next_term[1]
        product[:order] += next_term[1 : order + 1]
        product[active] *= b
        product[active] += a * next_term[active]

        # B_n = c_n + (2n+1)/(n+1) x B_{n+1} - (n+1)/(n+2) B_{n+2}.
        result[active] *= -(n + 1) / (n + 2)
        result[active] += ((2 * n + 1) / (n + 1)) * product[active]
        result[0] += coefficients[n]
        next_term, result = result, next_term

    return next_term[:-1].T


def surface_kernel(latitude, longitude, lat, lon, response):
    """Synthesize the surface response in µGal/cm on a latitude strip.

    All angles are in radians. The returned values still need the cell
    areas, including the two half cells on grids that repeat Greenwich.
    """
    factors = response.total.to_value(u.uGal / u.cm) * (2 * response.degree + 1)
    orders = _orders(latitude, lat, factors)
    return _synthesize(orders, longitude, lon, response.degree)


def direct_kernel(latitude, longitude, lat, lon, response):
    """Prepare the truncated direct term for reuse across diagnostic waves.

    Keep real Fourier orders instead of another full global grid. The
    Clenshaw recurrence needs only one latitude strip of working memory.
    """
    factors = response.direct.to_value(u.uGal / u.cm) * (2 * response.degree + 1)
    orders = np.empty((latitude.size, factors.size))
    for start in range(0, latitude.size, 96):
        rows = slice(start, start + 96)
        orders[rows] = _orders(latitude[rows], lat, factors)

    def kernel(rows):
        return _synthesize(orders[rows], longitude, lon, response.degree)

    return kernel


def _synthesize(orders, longitude, lon, degree):
    """Evaluate one strip of real Fourier orders at the grid meridians."""

    # The first meridian need not be Greenwich. The unscaled inverse FFT
    # supplies both signs of each order for this real station kernel.
    phase = np.exp(1j * degree * (longitude[0] - lon))
    count = _longitude_count(longitude)
    kernel = irfft(orders * phase, n=count, axis=1, norm="forward")
    if count != longitude.size:
        kernel = np.column_stack((kernel, kernel[:, 0]))
    return kernel
