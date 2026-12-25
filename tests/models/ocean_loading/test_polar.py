"""Polar shoreline selection, projected water masks and BLQ provenance."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import shapefile

from gmeterpy.cli import otl
from gmeterpy.io import read_blq
from gmeterpy.models.ocean_loading import _coastline, _eot20, eot20_harmonics
from gmeterpy.models.ocean_loading._regional import _water_nodes, regional_water

ATLAS = Path(__file__).parent / "data" / "ocean_tides.zip"


def _rectangle(west, south, east, north):
    return [(west, south), (west, north), (east, north), (east, south), (west, south)]


@pytest.fixture
def coasts(monkeypatch, tmp_path):
    stream = BytesIO()
    with shapefile.Writer(shp=stream, shapeType=shapefile.POLYGON) as writer:
        writer.poly([_rectangle(-15, 84, 15, 86)])
        writer.poly([_rectangle(-3, -61, 3, -59)])
    data = stream.getvalue()
    gshhg = replace(_coastline._GSHHG, digest=sha256(data).hexdigest())
    monkeypatch.setattr(_coastline, "_GSHHG", gshhg)
    with ZipFile(tmp_path / "GSHHG.zip", "w") as archive:
        archive.writestr(gshhg.member, data)

    # At 180°, EPSG:3031 gives x = 0 and y ≈ −1,089 km at 80° S.
    # Open water straddles the meridian to the north of the station.
    # An ice shelf covers the entire second opening to its south.
    land = _rectangle(-120_000, -1_220_000, 120_000, -400_000)
    shelf = _rectangle(-20_000, -1_080_000, 20_000, -1_075_000)
    products = []
    for release, product in zip(("7_12", "7_13"), _coastline._SCAR, strict=True):
        width = 20_000 if release == "7_12" else 21_000
        water = _rectangle(-width, -1_105_000, width, -1_100_000)
        shp, dbf = BytesIO(), BytesIO()
        with shapefile.Writer(shp=shp, dbf=dbf, shapeType=shapefile.POLYGON) as writer:
            writer.field("surface", "C")
            writer.poly([land, water[::-1], shelf[::-1]])
            writer.record("land")
            writer.poly([shelf])
            writer.record("ice shelf")

        product = replace(
            product,
            digest=sha256(shp.getvalue()).hexdigest(),
            surface_digest=sha256(dbf.getvalue()).hexdigest(),
        )
        products.append(product)
        with ZipFile(tmp_path / f"ADD{release}.zip", "w") as archive:
            for ext, blob in [("shp", shp), ("dbf", dbf)]:
                name = f"add_coastline_high_res_polygon_v{release}.{ext}"
                (tmp_path / name).write_bytes(blob.getvalue())
                archive.writestr(name, blob.getvalue())

    monkeypatch.setattr(_coastline, "_SCAR", tuple(products))
    return tmp_path


@pytest.mark.parametrize(
    ("latitude", "longitude", "product", "label"),
    [
        (85, 0, "GSHHG", "GSHHG 2.3.7"),
        (-60, 0, "GSHHG", "GSHHG 2.3.7"),
        (-85, 180, "ADD7_12", "SCAR ADD v7.12"),
        (-85, -180, "ADD7_13", "SCAR ADD v7.13"),
    ],
)
def test_regional_limits_and_gravity_blq(
    coasts, monkeypatch, latitude, longitude, product, label
):
    # The small archive has only one wet node, far outside these dry disks.
    monkeypatch.setattr(_eot20, "_LAT", np.linspace(-90, 90, 5))
    monkeypatch.setattr(_eot20, "_LON", np.linspace(0, 360, 9))
    output = coasts / "site.blq"

    otl.main(
        [
            "--model=eot20",
            str(ATLAS),
            str(output),
            f"--coastline={coasts / (product + '.zip')}",
            "--station=Site",
            f"--lat={latitude}",
            f"--lon={longitude}",
            "--height=25",
        ]
    )
    table = read_blq(output)
    station = table.gravity_harmonics("Site")

    assert station.latitude_deg == latitude
    assert station.longitude_deg == longitude
    assert len(station.coefficients_uGal) == 10
    assert all(abs(x) > 0 for x in station.coefficients_uGal)
    assert "Maximum regional extrapolation 0.000000 km" in table.comments
    method = next(line for line in table.comments if label in line)
    assert ("FES2014" in method) == (abs(latitude) > 66)
    if latitude < -60:
        assert "land and ice" in method and "Gerrish et al." in method
        for ext in ("shp", "dbf"):
            name = f"add_coastline_high_res_polygon_v{product[3:]}.{ext}"
            digest = sha256((coasts / name).read_bytes()).hexdigest()
            assert f"SHA256 {name} {digest}" in table.comments


def test_antarctic_hole_crosses_date_line(coasts):
    archive = coasts / "ADD7_12.zip"
    geometry = coasts / "add_coastline_high_res_polygon_v7_12.shp"
    east, source = _coastline.regional_land(archive, -80, 180)
    west, extracted = _coastline.regional_land(geometry, -80, -180)

    latitude, longitude, angle, area, _ = _water_nodes(east, -80, 180)
    other = _water_nodes(west, -80, -180)

    assert source == extracted
    assert np.all((-79.91 < latitude) & (latitude < -79.84))
    assert np.any(longitude > 180) and np.any(longitude < 180)
    np.testing.assert_array_equal(other[0], latitude)
    np.testing.assert_allclose(other[1] + 360, longitude)
    np.testing.assert_array_equal(other[2], angle)
    np.testing.assert_array_equal(other[3], area)

    # Only one nearby height is available, on the western side of the seam.
    water = regional_water(east, np.array([-79.875]), np.array([180.125]), -80, 180, 25)
    value, gap = water.integrate(np.array([[3 - 4j]]), "M2")

    assert 20 < gap < 25
    assert value == pytest.approx(water.weights.sum() * (3 - 4j))
    with pytest.raises(ValueError, match="inside SCAR ADD land"):
        _coastline.regional_land(geometry, -79.88, 180)


@pytest.mark.parametrize("latitude", [-85.01, 85.01])
def test_reject_beyond_regional_limit_before_reading(latitude):
    with pytest.raises(ValueError, match="85°"):
        eot20_harmonics(
            ATLAS,
            point="Ice",
            latitude_deg=latitude,
            longitude_deg=0,
            height_above_sea_m=20,
            coastline="absent.zip",
        )


def test_reject_wrong_hemisphere_and_release(coasts):
    with pytest.raises(ValueError, match="SCAR ADD"):
        _coastline.regional_land(coasts / "GSHHG.zip", -70, 0)
    with pytest.raises(ValueError, match="GSHHG"):
        _coastline.regional_land(coasts / "ADD7_12.zip", 70, 0)

    shoreline = coasts / "add_coastline_high_res_polygon_v7_12.shp"
    shoreline.write_bytes(b"another edition")
    with pytest.raises(ValueError, match=r"SCAR ADD v7\.12"):
        _coastline.regional_land(shoreline, -70, 0)


def test_ice_masks_water_but_cannot_support_a_station(coasts):
    path = coasts / "ADD7_13.zip"
    dry, _ = _coastline.regional_land(path, -80, 180)

    assert dry(180, -80.1)
    with pytest.raises(ValueError, match="inside SCAR ADD land"):
        _coastline.regional_land(path, -80.1, 180)


def test_antarctic_surface_table_must_match_the_geometry(coasts):
    path = coasts / "add_coastline_high_res_polygon_v7_13.shp"
    path.with_suffix(".dbf").write_bytes(b"wrong release")
    with pytest.raises(ValueError, match="matching SCAR ADD surface table"):
        _coastline.regional_land(path, -80, 180)

    archive = coasts / "incomplete.zip"
    with ZipFile(archive, "w") as out:
        out.write(path, path.name)
    with pytest.raises(ValueError, match=r"exactly one .*7_13\.dbf"):
        _coastline.regional_land(archive, -80, 180)

    with ZipFile(archive, "a") as out:
        other = coasts / "add_coastline_high_res_polygon_v7_12.shp"
        out.write(other, other.name)
    with pytest.raises(ValueError, match="exactly one supported SCAR ADD"):
        _coastline.regional_land(archive, -80, 180)
