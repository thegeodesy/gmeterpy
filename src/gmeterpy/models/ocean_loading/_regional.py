"""Station-centred quadrature and local sampling of complex tide heights."""

from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree

from ._convolution import (
    _RADIUS_M,
    REGIONAL_RADIUS_M,
    gravity_weights,
    regional_fraction,
)


def _water_nodes(land, lat_deg, lon_deg, *, resolution=2):
    """Locate wet annular sectors, retaining longitudes across the date line."""
    edges_m = np.r_[0, np.geomspace(0.2, REGIONAL_RADIUS_M, 320 * resolution + 1)]
    edges = edges_m / _RADIUS_M
    mid = (edges[1:] + edges[:-1]) / 2
    count = 360 * resolution
    azimuth = (np.arange(count) + 0.5) * 2 * np.pi / count

    # Direct spherical geodesic from the sensor to each sector midpoint.
    lat = np.deg2rad(lat_deg)
    angle = mid[:, None]
    phi = np.arcsin(
        np.sin(lat) * np.cos(angle) + np.cos(lat) * np.sin(angle) * np.cos(azimuth)
    )
    delta = np.arctan2(
        np.sin(azimuth) * np.sin(angle) * np.cos(lat),
        np.cos(angle) - np.sin(lat) * np.sin(phi),
    )
    latitude = np.rad2deg(phi)
    longitude = lon_deg + np.rad2deg(delta)
    ring, sector = np.where(~shapely.contains_xy(land, longitude, latitude))

    # Exact sector area divided by 4πR², including partial regional weights.
    area = np.sin(mid) * np.sin(np.diff(edges) / 2) / count
    area *= regional_fraction(mid * _RADIUS_M)
    return latitude[ring, sector], longitude[ring, sector], mid[ring], area[ring]


@dataclass(frozen=True)
class RegionalWater:
    """Reusable geometry for the regional part of one station calculation."""

    rows: slice
    columns: np.ndarray
    north: np.ndarray
    east: np.ndarray
    locations: np.ndarray
    weights: np.ndarray

    def integrate(self, heights, wave):
        """Integrate one wave and report the largest sample distance in km.

        `heights` holds the selected latitude rows at all atlas longitudes,
        in complex centimetres. Build the nearest-neighbour search per wave
        because the supported cells can differ among constituents.
        """
        if not self.weights.size:
            return 0j, 0.0

        local = heights[:, self.columns]
        wet = local != 0
        if self.east.size > 1 and self.east[0] == self.east[-1]:
            # The repeated Greenwich node is one location. Average the two
            # heights when both exist. Opposite phases can cancel exactly
            # without turning a supported ocean node into land.
            pair = local[:, [0, -1]]
            count = np.count_nonzero(pair, axis=1)
            local[:, 0] = pair.sum(axis=1) / np.maximum(count, 1)
            wet[:, 0] = count > 0
            wet[:, -1] = False

        i, j = np.nonzero(wet)
        if not i.size:
            raise ValueError(f"No supported regional ocean heights for {wave}")
        tree = cKDTree(np.column_stack((self.north[i], self.east[j])))
        distance, index = tree.query(self.locations)

        value = self.weights @ local[i, j][index]
        max_km = np.deg2rad(distance.max()) * _RADIUS_M / 1000
        return complex(value), float(max_km)


def regional_water(land, latitude, longitude, lat_deg, lon_deg, height_m):
    """Prepare the wet mesh and the atlas search window for one station."""
    phi, lam, angle, area = _water_nodes(land, lat_deg, lon_deg)
    weights = gravity_weights(2 * np.sin(angle / 2), area, height_m)

    # Use a common local plane for donor selection and distance reporting.
    # The integration itself uses the spherical areas and distances above.
    scale = np.cos(np.deg2rad(lat_deg))
    east = ((longitude % 360 - lon_deg + 180) % 360 - 180) * scale
    positions = np.column_stack((phi, (lam - lon_deg) * scale))

    # Allow for gaps between the shoreline and the atlas wet mask.
    start = np.searchsorted(latitude, lat_deg - 2.5, side="right")
    stop = np.searchsorted(latitude, lat_deg + 2.5)
    rows = slice(start, stop)
    columns = np.flatnonzero(np.abs(east) < 2.5)
    return RegionalWater(
        rows, columns, latitude[rows], east[columns], positions, weights
    )
