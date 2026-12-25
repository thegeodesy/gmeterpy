"""Station-centred quadrature and local sampling of complex tide heights."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from ._convolution import (
    _RADIUS_M,
    REGIONAL_RADIUS_M,
    gravity_weights,
    regional_fraction,
    split_weights,
)

if TYPE_CHECKING:
    from ._local import LocalAttraction


def _water_nodes(is_land, lat_deg, lon_deg, *, resolution=2, radius_m=None):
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
    ring, sector = np.where(~is_land(longitude, latitude))

    # Exact sector area divided by 4πR², including partial regional weights.
    taper = regional_fraction(mid * _RADIUS_M)
    area = np.sin(mid) * np.sin(np.diff(edges) / 2) / count * taper

    # A local disk may end inside a ring. Keep the original midpoint,
    # wet mask and taper, and split only the spherical area of that ring.
    inner = None
    if radius_m is not None:
        lower = edges[:-1]
        stop = np.clip(radius_m / _RADIUS_M, lower, edges[1:])
        partial = np.sin((stop + lower) / 2) * np.sin((stop - lower) / 2)
        inner = (partial / count * taper)[ring]

    return latitude[ring, sector], longitude[ring, sector], mid[ring], area[ring], inner


@dataclass(frozen=True)
class RegionalWater:
    """Reusable geometry for the regional part of one station calculation."""

    rows: slice
    columns: np.ndarray
    north: np.ndarray
    east: np.ndarray
    locations: np.ndarray
    weights: np.ndarray
    local: "LocalAttraction | None"
    inner_height: np.ndarray | None
    components: tuple[np.ndarray, ...] | None = None

    def integrate(self, heights, wave, *, support=None, mean=0j, integral=None):
        """Integrate one wave and report the largest sample distance in km.

        `heights` holds the selected latitude rows at all atlas longitudes,
        in complex centimetres. An explicit boolean `support` mask of
        the same shape retains genuine wet zeros. Without it, zero marks
        missing data as in EOT20. Support can differ among constituents.
        Subtract the source grid's complex wet-area mean in centimetres
        only from sampled atlas heights, leaving gauge observations intact.
        """
        replacement = self.local.effects_uGal.get(wave) if self.local else None
        collect = self.components is not None and integral is not None
        if collect and replacement is not None:
            integral.replacement = replacement

        if not self.weights.size:
            return replacement or 0j, 0.0

        local = heights[:, self.columns]
        wet = local != 0 if support is None else support[:, self.columns]
        if self.east.size > 1 and self.east[0] == self.east[-1]:
            # The repeated Greenwich node is one location. Average the two
            # heights when both exist. Opposite phases can cancel exactly
            # without turning a supported ocean node into land.
            valid = wet[:, [0, -1]]
            pair = np.where(valid, local[:, [0, -1]], 0)
            count = np.count_nonzero(valid, axis=1)
            local[:, 0] = pair.sum(axis=1) / np.maximum(count, 1)
            wet[:, 0] = count > 0
            wet[:, -1] = False

        i, j = np.nonzero(wet)
        if not i.size:
            raise ValueError(f"No supported regional ocean heights for {wave}")
        tree = cKDTree(np.column_stack((self.north[i], self.east[j])))
        distance, index = tree.query(self.locations)

        samples = local[i, j][index]
        if mean:
            samples = samples - mean

        value = self.weights @ samples
        if replacement is not None:
            removed = self.inner_height @ samples
            value += replacement - removed
            if collect:
                integral.removed = removed

        if collect:
            # Samples already have the source mean removed for the wet
            # policy. Only the global terms still need that adjustment.
            integral.terms += [part @ samples for part in self.components]

        max_km = np.deg2rad(distance.max()) * _RADIUS_M / 1000
        return complex(value), float(max_km)


def regional_water(
    is_land,
    latitude,
    longitude,
    lat_deg,
    lon_deg,
    height_m,
    local=None,
    *,
    diagnostics=False,
):
    """Prepare the wet mesh and the atlas search window for one station."""
    radius = local.radius_m if local else None
    phi, lam, angle, area, inner = _water_nodes(
        is_land, lat_deg, lon_deg, radius_m=radius
    )
    chord = 2 * np.sin(angle / 2)
    weights = gravity_weights(chord, area, height_m)

    inner_height = None
    if inner is not None:
        # The common surface attraction and elastic response cancel here.
        inner_height = gravity_weights(chord, inner, height_m) - gravity_weights(
            chord, inner, 0
        )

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
        rows,
        columns,
        latitude[rows],
        east[columns],
        positions,
        weights,
        local,
        inner_height,
        split_weights(weights, chord, area, height_m) if diagnostics else None,
    )
