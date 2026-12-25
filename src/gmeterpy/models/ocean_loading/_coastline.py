"""Resolve regional land and ice around a gravity station."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zipfile import Path as ZipPath
from zlib import error as ZlibError

import numpy as np
import shapefile
import shapely
from pyproj import Transformer
from shapely.affinity import translate

# Largest uncompressed SHP and DBF among the supported releases.
_MAX_GEOMETRY_BYTES = 161_320_396
_MAX_SURFACE_BYTES = 4_513_566


@dataclass(frozen=True)
class _Shoreline:
    """Pin each input independently of how the provider compressed it."""

    member: str
    digest: str
    description: str
    surface_digest: str | None = None

    @property
    def sources(self):
        path = Path(self.member)
        files = ((path.name, self.digest),)
        if self.surface_digest is not None:
            files += ((path.with_suffix(".dbf").name, self.surface_digest),)
        return files


# Wessel and Smith, https://www.soest.hawaii.edu/pwessel/gshhg/
_GSHHG = _Shoreline(
    "GSHHS_shp/f/GSHHS_f_L1.shp",
    "121435427911ea80624802e0f352d777eaf6ba6966ca5f07e687650e95329fd9",
    "GSHHG 2.3.7 full-resolution L1",
)
_SCAR = (
    _Shoreline(
        "add_coastline_high_res_polygon_v7_12.shp",
        "84ac271131138aa38d8e320d67062db9ce6f260c67e99c9da96e664ab5079285",
        "SCAR ADD v7.12 clipped land and ice (Gerrish et al. 2026, CC BY 4.0, "
        "https://doi.org/10.5285/13c4d2f1-8903-4d7f-8977-592121975554)",
        "c55f018914a2b4b33e9e93fe534547c09b5e3c561c4e62b76f0922e3aaf0a553",
    ),
    _Shoreline(
        "add_coastline_high_res_polygon_v7_13.shp",
        "43e20166bfbed55dd678d9163f436512c3bd5f999898d1027d9662ee25461258",
        "SCAR ADD v7.13 clipped land and ice (Gerrish et al. 2026, CC BY 4.0, "
        "https://doi.org/10.5285/1c81cf24-576f-43df-be72-a5c7dbb51ffb)",
        "045d22217bf42b5622f89a8fe18f56b826472799f6845b14d956d8b0e65cb378",
    ),
)


def _checked_files(path, products):
    """Identify the geometry by its digest and check any paired surface data."""
    with path.open("rb") as stream:
        geometry = stream.read(_MAX_GEOMETRY_BYTES + 1)
    digest = sha256(geometry).hexdigest()
    product = next((p for p in products if p.digest == digest), None)
    if product is None:
        expected = " or ".join(p.description.partition(" (")[0] for p in products)
        raise ValueError(f"Expected shoreline geometry for {expected}")

    attributes = None
    if product.surface_digest is not None:
        dbf = path.parent / (path.stem + ".dbf")
        with dbf.open("rb") as stream:
            attributes = stream.read(_MAX_SURFACE_BYTES + 1)
        if sha256(attributes).hexdigest() != product.surface_digest:
            raise ValueError(f"Expected the matching SCAR ADD surface table {dbf.name}")

    return product, geometry, attributes


def _files(source, antarctic):
    """Read one supported release from a provider ZIP or extracted files."""
    path = Path(source)
    products = _SCAR if antarctic else (_GSHHG,)
    if path.suffix.lower() == ".shp":
        return _checked_files(path, products)

    name = "SCAR ADD" if antarctic else "GSHHG"
    try:
        with ZipFile(path) as archive:
            members = archive.namelist()
            matches = [p for p in products for m in members if p.member == m]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one supported {name} shoreline")
            product = matches[0]
            for member, _ in product.sources[1:]:
                if members.count(member) != 1:
                    raise ValueError(f"Expected exactly one {member} in {name}")
            return _checked_files(ZipPath(archive, at=product.member), matches)
    except (BadZipFile, ZlibError, RuntimeError) as exc:
        raise ValueError(f"Invalid {name} archive: {exc}") from exc


def _geographic_boxes(latitude_deg, longitude_deg):
    """Cover the 80 km disk, allowing for GSHHG's split at the date line."""
    half_width = 1 / np.cos(np.deg2rad(latitude_deg))
    for offset in (-360, 0, 360):
        centre = longitude_deg - offset
        west, east = centre - half_width, centre + half_width
        if west < 180 and east > -180:
            yield (west, latitude_deg - 1, east, latitude_deg + 1), offset


def _pieces(reader, boxes):
    """Clip in the source CRS and join the two sides of the GSHHG seam."""
    for bounds, offset in boxes:
        for shape in reader.iterShapes(bbox=bounds):
            # Each record in the supported releases has one exterior ring.
            # SCAR also has interior rings that must remain open water.
            shell, *holes = np.split(np.asarray(shape.points), shape.parts[1:])
            polygon = shapely.Polygon(shell, holes)
            clipped = shapely.clip_by_rect(polygon, *bounds)
            if clipped.is_empty:
                continue
            if not clipped.is_valid:
                clipped = shapely.make_valid(clipped)
            if offset:
                clipped = translate(clipped, xoff=offset)
            yield shape.oid, clipped


def regional_land(source, latitude_deg, longitude_deg):
    """Return a dry-sector test for WGS84 longitudes and latitudes and its source."""
    antarctic = latitude_deg < -60
    if antarctic:
        project = Transformer.from_crs(4326, 3031, always_xy=True)
        x, y = project.transform(longitude_deg, latitude_deg, errcheck=True)
        # A 105 km half-width covers the 80 km disk including stereographic
        # scale distortion. Keep the mask projected even across ±180°.
        boxes = [((x - 105_000, y - 105_000, x + 105_000, y + 105_000), 0)]
    else:
        project = None
        x, y = longitude_deg, latitude_deg
        boxes = _geographic_boxes(latitude_deg, longitude_deg)

    product, geometry, attributes = _files(source, antarctic)
    land, ice = [], []
    with (
        BytesIO(geometry) as shp,
        BytesIO(attributes) as dbf,
        shapefile.Reader(shp=shp, dbf=dbf if antarctic else None) as reader,
    ):
        for index, polygon in _pieces(reader, boxes):
            if antarctic and reader.record(index).surface != "land":
                ice.append(polygon)
            else:
                land.append(polygon)

    # Ice shelves, tongues and rumples mask regional water. They cannot
    # establish that a gravimeter is on grounded land.
    ground = shapely.union_all(land)
    if not shapely.contains_xy(ground, x, y):
        name = "SCAR ADD" if antarctic else "GSHHG"
        raise ValueError(
            f"Station must lie inside {name} land. Check coordinates and shoreline"
        )

    dry = shapely.union_all([ground, *ice]) if ice else ground
    shapely.prepare(dry)

    def contains(longitude, latitude):
        if project is not None:
            longitude, latitude = project.transform(longitude, latitude, errcheck=True)
        return shapely.contains_xy(dry, longitude, latitude)

    return contains, product
