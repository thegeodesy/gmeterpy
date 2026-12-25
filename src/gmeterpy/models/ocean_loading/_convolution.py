"""Spherical Green's function for regional and global ocean loading."""

from functools import lru_cache

import numpy as np
from astropy import units as u
from scipy.interpolate import CubicSpline

from ._response import gravity_response

_RADIUS_M = 6_371_000.0
_DEGREE = 16_384
REGIONAL_RADIUS_M = 80_000


def _elastic_spline(factors):
    """Sum the smooth part after removing the constant high-degree tail."""
    # The generating function for Legendre polynomials gives sum(P_n) = 1/q,
    # where q is the unit-sphere chord. Restore this part without tapering it.
    degree = len(factors) - 1
    n = np.arange(degree + 1)
    taper = (1 + np.cos(np.pi * np.clip(2 * n / degree - 1, 0, 1))) / 2
    residual = (factors - factors[-1]) * taper

    angle = np.linspace(0, np.pi, 2 * degree + 1)
    values = np.polynomial.legendre.legval(np.cos(angle), residual)
    return CubicSpline(angle, values)


@lru_cache(maxsize=1)
def _response():
    """Reuse the same surface response and its input digests across stations."""
    response = gravity_response(_DEGREE)
    scale = response.direct[0].to_value(u.uGal / u.cm)
    factors = response.elastic_factor
    return scale, factors[-1], _elastic_spline(factors), response.source_sha256


def _area(latitude, longitude):
    """Cell areas divided by 4πR² on a regular grid including both meridians."""
    half = (latitude[1] - latitude[0]) / 2
    north = np.minimum(latitude + half, np.pi / 2)
    south = np.maximum(latitude - half, -np.pi / 2)
    strip = np.sin(north) - np.sin(south)

    # The two boundary columns can carry different heights.
    width = np.full(longitude.size, longitude[1] - longitude[0])
    width[[0, -1]] *= 0.5
    return np.outer(strip, width) / (4 * np.pi)


def regional_fraction(distance_m):
    """Give the regional mesh full weight to 40 km, tapering to zero at 80 km."""
    fraction = np.clip(2 * distance_m / REGIONAL_RADIUS_M - 1, 0, 1)
    return 0.5 + 0.5 * np.cos(np.pi * fraction)


def plane_response(solid_angle):
    """Return Gρ times the water solid angle in µGal per metre of rise."""
    scale = _response()[0]  # 2πGρ in µGal/cm
    return scale * 100 * solid_angle / (2 * np.pi)


def gravity_weights(chord, area, height_m):
    """Convert normalized areas and nonzero unit-sphere chords to µGal/cm."""
    # Only the water attraction is continued to the sensor height. The
    # deformation and induced potential use the surface response.
    scale, tail, smooth, _ = _response()
    elevation = height_m / _RADIUS_M
    direct = (2 * elevation + chord**2) / (
        (1 + elevation) * chord**2 + elevation**2
    ) ** 1.5
    elastic = tail / chord + smooth(2 * np.arcsin(chord / 2))

    return scale * area * (direct + elastic)


def station_weights(
    latitude, longitude, lat_deg, lon_deg, height_m, exclusion_m, *, regional=False
):
    """Return gravity weights in µGal/cm, excluded nodes and response digests.

    The grid coordinates are in degrees. Inland calculations must reject
    supported loads in the excluded cap. For regional integration the
    complementary annular weights replace this cap and the mask is None.
    """
    lat, lon = np.deg2rad([lat_deg, lon_deg])
    phi, lam = np.deg2rad(latitude), np.deg2rad(longitude)
    haversine = np.sin((phi[:, None] - lat) / 2) ** 2 + (
        np.cos(phi[:, None]) * np.cos(lat) * np.sin((lam - lon) / 2) ** 2
    )
    chord = 2 * np.sqrt(np.clip(haversine, 0, 1))
    area = _area(phi, lam)
    if regional:
        excluded = None
        nearby = chord <= 2 * np.sin(REGIONAL_RADIUS_M / (2 * _RADIUS_M))
        distance = 2 * _RADIUS_M * np.arcsin(chord[nearby] / 2)
        area[nearby] *= 1 - regional_fraction(distance)
    else:
        excluded = chord <= 2 * np.sin(exclusion_m / (2 * _RADIUS_M))
        area[excluded] = 0

    # Avoid evaluating the singular kernel at a dry or replaced node.
    chord[area == 0] = 1
    return gravity_weights(chord, area, height_m), excluded, _response()[-1]
