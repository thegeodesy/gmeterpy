"""Independent geometric controls for local water attraction."""

import json
from functools import partial

import numpy as np
import pytest
import shapely
from pyproj import Proj

from gmeterpy.models.ocean_loading import eot20_harmonics
from gmeterpy.models.ocean_loading._convolution import gravity_weights, plane_response
from gmeterpy.models.ocean_loading._local import (
    LocalAttraction,
    _solid_angle,
    _water,
    local_attraction,
)
from gmeterpy.models.ocean_loading._regional import _water_nodes, regional_water


def test_surveyed_rectangular_basin_within_land():
    project = Proj(proj="aeqd", ellps="WGS84", lat_0=54, lon_0=8)

    def ring(left, bottom, right, top):
        x, y = shapely.box(left, bottom, right, top).exterior.xy
        lon, lat = project(x, y, inverse=True)
        return list(zip(lon, lat, strict=True))

    # The land extends beyond the local disk. Only its rectangular hole
    # should attract the sensor. Both rings use the same winding.
    rings = [ring(-600, -600, 600, 600), ring(50, -60, 150, 200)]
    geometry = {"type": "Polygon", "coordinates": rings}
    data = json.dumps({"type": "Feature", "properties": {}, "geometry": geometry})

    water = _water(data, 54, 8, 500)
    slope = plane_response(_solid_angle(water, 30))

    def corner(x, y):
        return np.arctan2(x * y, 30 * np.sqrt(x**2 + y**2 + 30**2))

    angle = corner(150, 200) - corner(50, 200) - corner(150, -60) + corner(50, -60)
    assert water.area == pytest.approx(26_000)
    assert slope == pytest.approx(1e8 * 6.67428e-11 * 1027 * angle, rel=1e-9)
    assert _solid_angle(water, 0) == 0


@pytest.mark.parametrize("collection", [False, True])
def test_distance_at_the_date_line(collection):
    islands = [
        shapely.box(179.999, -0.001, 180, 0.001),
        shapely.box(-180, -0.001, -179.999, 0.001),
    ]
    data = json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {},
                    "geometry": json.loads(shapely.to_geojson(p)),
                }
                for p in islands
            ],
        }
    )

    if not collection:
        data = shapely.to_geojson(shapely.MultiPolygon(islands))

    east = _water(data, 0, 180, 1000)
    west = _water(data, 0, -180, 1000)

    assert east.distance(shapely.Point(0, 0)) == pytest.approx(110.5743, abs=0.001)
    assert _solid_angle(east, 25) == pytest.approx(_solid_angle(west, 25), abs=1e-10)


def test_island_with_a_uniform_tide():
    origin = shapely.Point(0, 0)
    island = origin.buffer(50, quad_segs=1024)
    water = origin.buffer(1000, quad_segs=1024).difference(island)

    angle = _solid_angle(water, 10)

    expected = 2 * np.pi * 10 * (1 / np.hypot(10, 50) - 1 / np.hypot(10, 1000))
    assert angle == pytest.approx(expected, rel=3e-7)


@pytest.mark.parametrize("height", [0, 10])
def test_full_gauge_attraction_of_a_spherical_annulus(tmp_path, height):
    # A 1 m tide with 90° lag surrounds a circular island of radius 50 m.
    project = Proj(proj="aeqd", ellps="WGS84", lat_0=0, lon_0=0)
    x, y = shapely.Point(0, 0).buffer(50, quad_segs=1024).exterior.xy
    lon, lat = project(x, y, inverse=True)
    survey = tmp_path / "land.geojson"
    survey.write_text(shapely.to_geojson(shapely.Polygon(zip(lon, lat, strict=True))))
    gauge = tmp_path / "harbour.csv"
    gauge.write_text("constituent,amplitude_m,greenwich_lag_deg\nM2,1,90\n")

    disk = local_attraction(survey, gauge, 1000, 0, 0, height, integration="full")
    surface, elastic, increment = disk.gauge_terms["M2"]

    # Integrate Newtonian attraction analytically in the dimensionless
    # slant range from the instrument to each edge of the annulus.
    def primitive(radius, elevation):
        e = elevation / 6_371_000
        chord = 2 * np.sin(radius / (2 * 6_371_000))
        distance = np.hypot(np.sqrt(1 + e) * chord, e)
        return (distance - e * (2 + e) / distance) / (2 * (1 + e) ** 2)

    def attraction(elevation):
        scale = 2 * np.pi * 6.67428e-11 * 1027 * 1e8
        return -1j * scale * (primitive(1000, elevation) - primitive(50, elevation))

    assert surface == pytest.approx(attraction(0), rel=1e-6)
    assert abs(elastic) > 0
    atlas_direct = -100j * (disk.components[0] + disk.components[2]).sum()
    assert atlas_direct == pytest.approx(attraction(height), rel=2e-5)
    if height:
        assert surface + increment == pytest.approx(attraction(height), rel=1e-6)
    else:
        assert increment == 0


def test_full_zero_gauge_removes_all_terms_up_to_partial_ring(tmp_path):
    radius = 2224
    survey = tmp_path / "island.geojson"
    survey.write_text(shapely.to_geojson(shapely.box(-0.01, -0.01, 0.01, 0.01)))
    gauge = tmp_path / "harbour.csv"
    gauge.write_text("constituent,amplitude_m,greenwich_lag_deg\nM2,0,0\n")
    disk = local_attraction(survey, gauge, radius, 0, 0, 80, integration="full")
    land = partial(shapely.contains_xy, shapely.box(-2, -2, 0, 2))
    axis = np.array([0.0])
    height = np.array([[3 - 4j]])

    regional = regional_water(land, axis, axis, 0, 0, 80)
    refined = regional_water(land, axis, axis, 0, 0, 80, local=disk)
    original, gap = regional.integrate(height, "M2")
    result, distance = refined.integrate(height, "M2")

    _, _, angle, area, inside = _water_nodes(land, 0, 0, radius_m=radius)
    removed = gravity_weights(2 * np.sin(angle / 2), inside, 80).sum()
    assert np.count_nonzero((inside > 0) & (inside < area)) == 360
    assert refined.weights.size == np.count_nonzero(area > inside)
    assert result == pytest.approx(original - removed * height.item(), abs=1e-11)
    assert distance == gap


def test_detailed_water_across_date_line_with_dry_regional_mesh(tmp_path):
    land = shapely.MultiPolygon(
        [
            shapely.box(179.999, -0.001, 180, 0.001),
            shapely.box(-180, -0.001, -179.999, 0.001),
        ]
    )
    survey = tmp_path / "land.geojson"
    survey.write_text(shapely.to_geojson(land))
    gauge = tmp_path / "harbour.csv"
    gauge.write_text("constituent,amplitude_m,greenwich_lag_deg\nK1,1,90\n")
    disk = local_attraction(survey, gauge, 1000, 0, 180, 10, integration="full")
    dry = partial(shapely.contains_xy, shapely.box(178, -2, 182, 2))
    regional = regional_water(
        dry, np.array([0.0]), np.array([179.99, 180.01]), 0, 180, 10, local=disk
    )

    # A supported zero on the west side remains a donor after mean
    # removal. The eastern donor supplies the opposite adjusted height.
    heights = np.array([[0j, 2 + 4j]])
    value, distance = regional.integrate(
        heights, "MF", support=np.array([[True, True]]), mean=1 + 2j
    )
    effect, gap = regional.integrate(heights * 0, "K1")

    assert regional.weights.size == 0
    assert 1 < distance < 1.6
    assert value == pytest.approx(0j, abs=1e-12)
    assert effect == pytest.approx(disk.gauge_terms["K1"].sum())
    assert gap == 0
    with pytest.raises(ValueError, match="No supported regional ocean heights for MF"):
        regional.integrate(heights * 0, "MF")


def test_unresolved_water_is_not_treated_as_dry(tmp_path):
    # A tiny hole on the east axis falls between two azimuths.
    land = shapely.box(-1, -1, 1, 1).difference(
        shapely.box(0.001, 0, 0.001001, 0.000001)
    )
    survey = tmp_path / "land.geojson"
    survey.write_text(shapely.to_geojson(land))

    with pytest.raises(ValueError, match="does not resolve"):
        local_attraction(survey, None, 1000, 0, 0, 10, integration="full")


def test_split_ring_removes_only_the_inner_height_increment():
    radius = 2224
    height = 80
    earth = 6_371_000
    land = partial(shapely.contains_xy, shapely.box(-2, -2, 0, 2))
    args = (land, np.array([0.0]), np.array([0.0]), 0, 0, height)
    heights = np.array([[3 - 4j]])
    # A zero gauge amplitude is a measurement. It still replaces the atlas.
    local = LocalAttraction(radius, {"M2": 0j, "K1": -2j}, "Synthetic", ())

    regional = regional_water(*args)
    refined = regional_water(*args, local=local)
    _, _, angle, area, inside = _water_nodes(land, 0, 0, radius_m=radius)

    # Exactly half of each spherical annulus is wet. The radius cuts
    # one ring, so a midpoint cutoff would fail the area identity.
    assert inside.sum() == pytest.approx(
        0.5 * np.sin(radius / (2 * earth)) ** 2, rel=1e-12
    )
    assert np.count_nonzero((inside > 0) & (inside < area)) == 360
    mass = 4 * np.pi * earth**2 * inside * 1027 * 0.01

    def attraction(h):
        vertical = h + 2 * earth * np.sin(angle / 2) ** 2
        separation = np.hypot(earth * np.sin(angle), vertical)
        return 6.67428e-11 * 1e8 * np.sum(mass * vertical / separation**3)

    original, gap = regional.integrate(heights, "M2")
    base = original - (attraction(height) - attraction(0)) * heights.item()
    assert refined.integrate(heights, "M2")[0] == pytest.approx(base, abs=1e-11)
    assert refined.integrate(heights, "K1")[0] == pytest.approx(base - 2j, abs=1e-11)
    assert refined.integrate(heights, "MM") == (original, gap)


@pytest.mark.parametrize(
    ("geometry", "error"),
    [
        ({"type": "Point", "coordinates": [0, 0]}, "land polygons"),
        ({"type": "FeatureCollection", "features": []}, "FeatureCollection"),
        ({"type": "Polygon", "crs": {}}, "crs"),
        ({"type": "Polygon", "coordinates": []}, "coordinates"),
        ({"type": "MultiPolygon", "coordinates": [[]]}, "rings"),
        ({"type": "Polygon", "coordinates": [[[0, 0, 0]] * 4]}, "closed 2D"),
        ({"type": "Polygon", "coordinates": [[[0, 91]] * 4]}, "WGS84"),
        ({"type": "Polygon", "coordinates": [[[True, 0]] * 4]}, "WGS84"),
        (
            {"type": "Polygon", "coordinates": [[[0, 0], [0, 1], [1, 0], [1, 1]]]},
            "closed",
        ),
        (
            json.loads(
                shapely.to_geojson(shapely.Polygon([(0, 0), (1, 1), (0, 1), (1, 0)]))
            ),
            "topology",
        ),
        (json.loads(shapely.to_geojson(shapely.box(0, 0, 1, 1))), "inside local"),
        (json.loads(shapely.to_geojson(shapely.box(-1, -1, 1, 1))), "No local water"),
    ],
)
def test_invalid_shoreline(geometry, error):
    with pytest.raises(ValueError, match=error):
        _water(json.dumps(geometry), 0, 0, 1000)


def test_reject_overlapping_parts_of_a_multipolygon():
    land = shapely.MultiPolygon([shapely.box(-1, -1, 1, 1), shapely.box(0, 0, 2, 2)])

    with pytest.raises(ValueError, match="Overlapping"):
        _water(shapely.to_geojson(land), 0, 0, 1000)


def test_local_inputs_require_regional_context():
    with pytest.raises(ValueError, match="requires coastline"):
        eot20_harmonics(
            "atlas",
            point="A",
            latitude_deg=0,
            longitude_deg=0,
            height_above_sea_m=2,
            local_shoreline="land.geojson",
            tide_gauge="gauge.csv",
            local_radius_m=500,
        )


@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("full", "requires coastline"),
        ("unknown", "local_integration"),
        (True, "local_integration"),
    ],
)
def test_invalid_or_incomplete_local_mode(mode, error):
    with pytest.raises(ValueError, match=error):
        eot20_harmonics(
            "atlas",
            point="A",
            latitude_deg=0,
            longitude_deg=0,
            height_above_sea_m=2,
            local_integration=mode,
        )


@pytest.mark.parametrize("radius", [0, -10, True, 40001, np.inf, np.nan])
def test_radius_cannot_overlap_regional_taper(radius):
    with pytest.raises(ValueError, match="Local radius"):
        eot20_harmonics(
            "atlas",
            point="A",
            latitude_deg=0,
            longitude_deg=0,
            height_above_sea_m=2,
            coastline="land.zip",
            local_shoreline="survey",
            tide_gauge="gauge",
            local_radius_m=radius,
        )
