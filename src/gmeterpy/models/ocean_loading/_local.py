"""Local, height-dependent water attraction at a coastal gravimeter."""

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

from ._convolution import REGIONAL_RADIUS_M, plane_response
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


def _water(shoreline, lat_deg, lon_deg, radius_m):
    """Clip the complement of local land to a disk centred at the sensor."""
    project = Proj(proj="aeqd", ellps="WGS84", lat_0=lat_deg, lon_0=lon_deg)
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


def local_attraction(shoreline, gauge, radius_m, lat_deg, lon_deg, height_m):
    """Convert uniform local water heights in metres into downward µGal."""
    if not _finite(radius_m, Real) or not 0 < radius_m <= REGIONAL_RADIUS_M / 2:
        raise ValueError("Local radius must be positive and at most 40000 m")

    raw = Path(shoreline).read_bytes()
    try:
        water = _water(raw, lat_deg, lon_deg, radius_m)
    except (GEOSException, ProjError) as exc:
        raise ValueError(f"Invalid local shoreline geometry: {exc}") from exc

    heights, description, inputs = gauge_heights(gauge)
    slope = plane_response(_solid_angle(water, height_m))
    effects = {w: slope * heights[w] for w in MAJOR if w in heights}

    method = (
        f"Local height attraction within {float(radius_m)} m for {', '.join(effects)} "
        f"from {description}, planar response {slope:.12g} uGal/m"
    )
    sources = (("local_shoreline.geojson", sha256(raw).hexdigest()), *inputs)
    return LocalAttraction(radius_m, effects, method, sources)
