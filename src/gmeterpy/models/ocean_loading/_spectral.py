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
from thegeodesy import u
from thegeodesy.numerics import longitude_count, longitude_synthesis, zonal_orders

from ._response import gravity_response


def spectral_response(grids, degree):
    """Choose one resolved band for every grid, including optional RE14."""
    if not isinstance(degree, Integral) or isinstance(degree, bool):
        raise TypeError("Expected an integer spherical harmonic degree")
    if degree < 0:
        raise ValueError("Spherical harmonic degree must be nonnegative")

    for grid in grids:
        # Both sine and cosine orders are required. At the longitude
        # Nyquist frequency the samples cannot distinguish them.
        count = longitude_count(np.deg2rad(grid.longitude))
        limit = min(grid.latitude.size - 1, (count - 1) // 2)
        if degree > limit:
            waves = ", ".join(grid.waves)
            raise ValueError(
                f"Spherical harmonic degree {degree} exceeds {limit} for the {waves} grid"
            )

    return gravity_response(int(degree))


def surface_kernel(latitude, longitude, lat, lon, response):
    """Synthesize the surface response in µGal/cm on a latitude strip.

    All angles are in radians. The returned values still need the cell
    areas, including the two half cells on grids that repeat Greenwich.
    """
    factors = response.total.m_as(u.uGal / u.cm) * (2 * response.degree + 1)
    orders = zonal_orders(latitude, lat, factors)
    return longitude_synthesis(orders, longitude, origin=lon)


def direct_kernel(latitude, longitude, lat, lon, response):
    """Prepare the truncated direct term for reuse across diagnostic waves.

    Keep real Fourier orders instead of another full global grid. The
    Clenshaw recurrence needs only one latitude strip of working memory.
    """
    factors = response.direct.m_as(u.uGal / u.cm) * (2 * response.degree + 1)
    orders = np.empty((latitude.size, factors.size))
    for start in range(0, latitude.size, 96):
        rows = slice(start, start + 96)
        orders[rows] = zonal_orders(latitude[rows], lat, factors)

    def kernel(rows):
        return longitude_synthesis(orders[rows], longitude, origin=lon)

    return kernel
