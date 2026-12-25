"""Integrate a surveyed shoreline around a coastal gravimeter."""

import json
import math
from dataclasses import dataclass
from hashlib import sha256
from numbers import Real
from pathlib import Path

import numpy as np
import shapely
from pyproj import Proj
from pyproj.exceptions import ProjError
from shapely.errors import GEOSException

from ._convolution import (
    _RADIUS_M,
    REGIONAL_RADIUS_M,
    gravity_weights,
    plane_response,
    split_weights,
)
from ._gauge import gauge_heights
from ._harmonics import MAJOR, _finite


def _project_ring(points, project):
    """Project one closed WGS84 ring onto the station's local plane."""
    if (
        not isinstance(points, list)
        or len(points) < 4
        or points[0] != points[-1]
        or any(
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(x) not in (int, float) for x in pair)
            or not (-180 <= pair[0] <= 180 and -90 <= pair[1] <= 90)
            for pair in points
        )
    ):
        raise ValueError(
            "Expected closed 2D shoreline rings in WGS84 longitude, latitude"
        )

    longitude, latitude = np.asarray(points, dtype=float).T
    east, north = project(longitude, latitude, errcheck=True)
    return np.column_stack((east, north))


def _geometry(item, project):
    """Project GeoJSON land polygons, preserving holes and island groups."""
    if not isinstance(item, dict) or "crs" in item:
        raise ValueError("Expected WGS84 GeoJSON without a crs override")
    kind = item.get("type")
    if kind == "Feature":
        return _geometry(item.get("geometry"), project)
    if kind == "FeatureCollection":
        features = item.get("features")
        if not isinstance(features, list) or not features:
            raise ValueError("Empty or invalid shoreline FeatureCollection")
        return shapely.union_all([_geometry(f, project) for f in features])
    if kind not in ("Polygon", "MultiPolygon"):
        raise ValueError("Expected land polygons in the local shoreline")

    coords = item.get("coordinates")
    if not isinstance(coords, list) or not coords:
        raise ValueError("Missing shoreline coordinates")
    polygons = []
    for rings in [coords] if kind == "Polygon" else coords:
        if not isinstance(rings, list) or not rings:
            raise ValueError("Missing shoreline rings")
        shell, *holes = [_project_ring(ring, project) for ring in rings]
        polygon = shapely.Polygon(shell, holes)
        if not polygon.is_valid:
            raise ValueError("Invalid local shoreline topology")
        polygons.append(polygon)

    # A GeoJSON MultiPolygon cut at ±180° can share a boundary after
    # projection. Dissolve such seams, rejecting overlaps of positive area.
    land = shapely.union_all(polygons)
    if not math.isclose(land.area, sum(p.area for p in polygons), rel_tol=1e-12):
        raise ValueError("Overlapping local shoreline polygons")
    return land


def _projection(lat_deg, lon_deg):
    return Proj(proj="aeqd", ellps="WGS84", lat_0=lat_deg, lon_0=lon_deg)


def _water(shoreline, lat_deg, lon_deg, radius_m):
    """Clip the complement of local land to a disk centred at the sensor."""
    project = _projection(lat_deg, lon_deg)
    land = _geometry(json.loads(shoreline), project)
    origin = shapely.Point(0, 0)
    if not land.contains(origin):
        raise ValueError("Station must lie inside local shoreline land")

    disk = origin.buffer(radius_m, quad_segs=1024)
    water = disk.difference(land)
    if water.is_empty:
        raise ValueError("No local water inside the specified radius")
    return water


def _solid_angle(water, height_m):
    """Return steradians subtended by planar water below the instrument."""
    if height_m == 0:
        return 0.0

    # Fan triangles share the station foot. The signed edge sum cancels
    # overlaps even for nonconvex rings. Use the plane-triangle formula
    # of van Oosterom and Strackee (1983), doi:10.1109/TBME.1983.325207.
    total = 0.0
    for polygon in shapely.get_parts(water):
        for i, ring in enumerate(shapely.get_rings(polygon)):
            x, y = np.asarray(ring.coords).T
            distance = np.hypot(np.hypot(x, y), height_m)
            u, v = x / (distance + height_m), y / (distance + height_m)
            cross = u[:-1] * v[1:] - v[:-1] * u[1:]
            dot = u[:-1] * u[1:] + v[:-1] * v[1:]
            angle = abs(2 * np.arctan2(cross, 1 + dot).sum())
            total += angle if i == 0 else -angle
    return total


@dataclass(frozen=True)
class LocalAttraction:
    """Replacement gravity effects and provenance for one station disk."""

    radius_m: float
    effects_uGal: dict[str, complex]
    method: str
    sources: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class LocalDisk:
    """Detailed water samples and gauge effects for one station.

    Locations are latitude and scaled longitude offset in degrees.
    The three rows of `components` give sea-level attraction, elastic
    response and height increment in µGal/cm per wet sector. Each
    gauge wave already has its three integrated effects in µGal.
    """

    radius_m: float
    locations: np.ndarray
    components: np.ndarray
    gauge_terms: dict[str, np.ndarray]
    method: str
    sources: tuple[tuple[str, str], ...]


def _disk(water, radius_m, lat_deg, lon_deg, height_m, gauge, sources):
    """Prepare the three spherical responses on the detailed water mask."""
    # Resolve the nearest shore even when its distance is a small fraction
    # of the survey radius. Start the first ring at the water's edge.
    first = water.distance(shapely.Point(0, 0))
    edges = np.geomspace(first, radius_m, 481)
    radius = (edges[1:] + edges[:-1]) / 2
    count = 1440
    azimuth = (np.arange(count) + 0.5) * 2 * np.pi / count
    east = radius[:, None] * np.sin(azimuth)
    north = radius[:, None] * np.cos(azimuth)
    shapely.prepare(water)
    ring, sector = np.nonzero(shapely.contains_xy(water, east, north))
    if not ring.size:
        raise ValueError("Local mesh does not resolve the water inside the disk")

    # Search the same plane as the outer mesh, including at the date line.
    project = _projection(lat_deg, lon_deg)
    lon, lat = project(
        east[ring, sector], north[ring, sector], inverse=True, errcheck=True
    )
    delta = (lon - lon_deg + 180) % 360 - 180
    locations = np.column_stack((lat, delta * np.cos(np.deg2rad(lat_deg))))

    # Area is the fraction of the whole sphere covered by one sector.
    angle = radius / _RADIUS_M
    area = np.sin(angle) * np.sin(np.diff(edges) / (2 * _RADIUS_M)) / count
    chord = 2 * np.sin(angle / 2)
    weights = gravity_weights(chord, area, height_m)
    parts = split_weights(weights, chord, area, height_m)
    components = np.asarray(parts)[:, ring]

    method = f"Full local integration within {float(radius_m)} m"
    gauge_terms = {}
    if gauge is None:
        method += " with atlas heights"
    else:
        heights, description, inputs = gauge_heights(gauge)
        sources += inputs

        # Subtract the planar attraction at the same sector midpoints,
        # then restore its polygon integral. Only the smooth spherical
        # remainder needs quadrature. Convert µGal/cm to µGal/m.
        uniform = 100 * components.sum(axis=1)
        plane = (
            (2 * np.pi / count)
            * height_m
            * radius
            * np.diff(edges)
            / np.hypot(radius, height_m) ** 3
        )
        uniform[2] += plane_response(_solid_angle(water, height_m) - plane[ring].sum())
        gauge_terms = {w: uniform * heights[w] for w in MAJOR if w in heights}
        method += (
            f", {', '.join(gauge_terms)} from {description}, atlas heights otherwise"
        )

    return LocalDisk(radius_m, locations, components, gauge_terms, method, sources)


def local_attraction(
    shoreline, gauge, radius_m, lat_deg, lon_deg, height_m, *, integration="height"
):
    """Resolve a station disk once for all constituents and atlas grids."""
    if not _finite(radius_m, Real) or not 0 < radius_m <= REGIONAL_RADIUS_M / 2:
        raise ValueError("Local radius must be positive and at most 40000 m")

    raw = Path(shoreline).read_bytes()
    try:
        water = _water(raw, lat_deg, lon_deg, radius_m)
    except (GEOSException, ProjError) as exc:
        raise ValueError(f"Invalid local shoreline geometry: {exc}") from exc

    sources = (("local_shoreline.geojson", sha256(raw).hexdigest()),)
    if integration == "full":
        return _disk(water, radius_m, lat_deg, lon_deg, height_m, gauge, sources)

    heights, description, inputs = gauge_heights(gauge)
    slope = plane_response(_solid_angle(water, height_m))
    effects = {w: slope * heights[w] for w in MAJOR if w in heights}

    method = (
        f"Local height attraction within {float(radius_m)} m for {', '.join(effects)} "
        f"from {description}, planar response {slope:.12g} uGal/m"
    )
    return LocalAttraction(radius_m, effects, method, sources + inputs)
