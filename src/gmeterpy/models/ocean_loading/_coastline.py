"""Read the full-resolution GSHHG land boundary around a gravity station."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

import numpy as np
import shapefile
import shapely
from shapely.affinity import translate

# GSHHG 2.3.7, https://www.soest.hawaii.edu/pwessel/gshhg/. Only the
# polygon coordinates enter the calculation. Check those bytes independently
# of how the distribution was compressed or named.
_MEMBER = "GSHHS_shp/f/GSHHS_f_L1.shp"
_DIGEST = "121435427911ea80624802e0f352d777eaf6ba6966ca5f07e687650e95329fd9"
_MAX_BYTES = 161_320_396


def _geometry(source):
    """Read the provider ZIP or its extracted level-one polygon file."""
    path = Path(source)
    if path.suffix.lower() == ".shp":
        with path.open("rb") as stream:
            data = stream.read(_MAX_BYTES + 1)
    else:
        try:
            with ZipFile(path) as archive:
                if archive.namelist().count(_MEMBER) != 1:
                    raise ValueError(f"Expected exactly one {_MEMBER} in GSHHG")
                with archive.open(_MEMBER) as stream:
                    data = stream.read(_MAX_BYTES + 1)
        except (BadZipFile, ZlibError, RuntimeError) as exc:
            raise ValueError(f"Invalid GSHHG archive: {exc}") from exc

    if sha256(data).hexdigest() != _DIGEST:
        raise ValueError("Expected the full-resolution GSHHG 2.3.7 level 1 shoreline")
    return data


def _pieces(reader, latitude_deg, longitude_deg):
    """Clip land in a one-degree latitude margin around the 80 km disk."""
    half_width = 1 / np.cos(np.deg2rad(latitude_deg))
    for offset in (-360, 0, 360):
        # GSHHG splits land at ±180°. Bring both halves into the station's
        # longitude interval before testing whether the instrument is on land.
        centre = longitude_deg - offset
        west, east = centre - half_width, centre + half_width
        if west >= 180 or east <= -180:
            continue
        bounds = (west, latitude_deg - 1, east, latitude_deg + 1)

        for shape in reader.iterShapes(bbox=bounds):
            polygon = shapely.Polygon(np.asarray(shape.points))
            clipped = shapely.clip_by_rect(polygon, *bounds)
            if clipped.is_empty:
                continue
            if not clipped.is_valid:
                clipped = shapely.make_valid(clipped)
            yield translate(clipped, xoff=offset) if offset else clipped


def gshhg_land(source, latitude_deg, longitude_deg):
    """Return local land polygons and the digest of the GSHHG geometry."""
    if latitude_deg < -60:
        raise ValueError(
            "GSHHG level 1 omits Antarctica and cannot be used south of 60° S"
        )

    with BytesIO(_geometry(source)) as stream, shapefile.Reader(shp=stream) as reader:
        land = shapely.union_all(list(_pieces(reader, latitude_deg, longitude_deg)))

    shapely.prepare(land)
    if not shapely.contains_xy(land, longitude_deg, latitude_deg):
        raise ValueError(
            "Station must lie inside GSHHG land. Check coordinates and shoreline"
        )
    return land, (Path(_MEMBER).name, _DIGEST)
