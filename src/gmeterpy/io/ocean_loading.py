"""Portable station gravity harmonics for offline ocean loading prediction."""

import json
from hashlib import sha256
from pathlib import Path

from gmeterpy.models.ocean_loading import OceanLoadingHarmonics

_FORMAT = "real, imaginary; gravity effect positive down; microgal"


def _digest(solution):
    canonical = json.dumps(
        solution, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate key in ocean loading file")
    return data


def _coefficient(pair):
    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or not all(type(value) in (int, float) for value in pair)
    ):
        raise ValueError("Expected a pair of real and imaginary gravity components")
    return complex(*pair)


def read_ocean_loading(path):
    """Read station gravity harmonics from a version 1 JSON solution.

    The checksum covers the complete solution, including any preparation
    records. Only the station and ocean loading terms enter prediction.
    A file containing other tidal effects never activates those effects.

    Parameters
    ----------
    path : str or pathlib.Path
        UTF-8 file containing a ``solution`` object and its ``sha256`` digest.
        Use `write_ocean_loading` to create a prediction file.

    Returns
    -------
    gmeterpy.models.ocean_loading.OceanLoadingHarmonics
        Station geometry, provenance and complex downward gravity coefficients
        in µGal, in the declared constituent order. The phase reference is
        Greenwich and the nodal convention is FES.

    Raises
    ------
    OSError
        If the station file cannot be opened.
    ValueError
        If the checksum, schema, geometry, conventions or coefficients are
        invalid. Duplicate keys and missing or extra constituents are rejected.

    Notes
    -----
    The digest identifies the solution independently of indentation and key
    ordering. It does not establish the accuracy or origin of the harmonics.
    See `write_ocean_loading` for a round-trip example.
    """
    document = json.loads(
        Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique
    )
    try:
        solution = document["solution"]
        checksum = _digest(solution)
        if document["sha256"] != checksum:
            raise ValueError("Ocean loading solution checksum mismatch")
        if type(solution["schema"]) is not int or solution["schema"] != 1:
            raise ValueError("Unsupported station solution schema")

        station = solution["station"]
        ocean = solution["ocean_loading"]
        if (
            ocean["format"] != _FORMAT
            or ocean["phase"] != "Greenwich"
            or ocean["nodal"] != "FES"
        ):
            raise ValueError("Unsupported gravity, phase or nodal convention")

        names = ocean["constituents"]
        coefficients = ocean["coefficients"]
        if not isinstance(names, list) or set(names) != set(coefficients.keys()):
            raise ValueError("Gravity coefficients must match the constituent list")

        return OceanLoadingHarmonics(
            point=station["point"],
            latitude_deg=station["latitude_deg"],
            longitude_deg=station["longitude_deg"],
            height_above_sea_m=station["height_above_sea_m"],
            recorded_elevation_m=station.get("recorded_elevation_m"),
            model=ocean["model"],
            method=ocean["method"],
            mass_policy=ocean["mass_policy"],
            constituents=tuple(names),
            coefficients_uGal=tuple(_coefficient(coefficients[w]) for w in names),
            solution_sha256=checksum,
            source_sha256=tuple(solution["source_sha256"].items()),
        )
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed ocean loading solution") from exc


def write_ocean_loading(path, harmonics):
    """Write a new, checksummed prediction file for one station.

    Save the quantities needed for prediction without storing the ocean
    grids. Keep the full preparation record separately. This compact file
    retains source digests but omits integration diagnostics and any other
    tidal models in the original solution.

    Parameters
    ----------
    path : str or pathlib.Path
        Destination in an existing directory. An existing file is preserved.
    harmonics : gmeterpy.models.ocean_loading.OceanLoadingHarmonics
        Downward gravity harmonics in µGal with Greenwich phase lags.

    Returns
    -------
    None
        Create a UTF-8 JSON file with schema version 1. The SHA-256 digest
        covers the compact, key-sorted JSON encoding of the solution.

    Raises
    ------
    TypeError
        If the input is not a prepared station solution.
    FileExistsError
        If the destination already exists.
    OSError
        If the file cannot be written.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from gmeterpy.models.ocean_loading import OceanLoadingHarmonics
    >>> from gmeterpy.io import read_ocean_loading, write_ocean_loading
    >>> station = OceanLoadingHarmonics(
    ...     point="A", latitude_deg=48, longitude_deg=15, height_above_sea_m=250,
    ...     model="Synthetic", method="Example", mass_policy="native",
    ...     constituents=("M2",), coefficients_uGal=(1.25 - 0.75j,),
    ... )
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "A.json"
    ...     write_ocean_loading(path, station)
    ...     read_ocean_loading(path).coefficients_uGal
    ((1.25-0.75j),)
    """
    if not isinstance(harmonics, OceanLoadingHarmonics):
        raise TypeError("Expected OceanLoadingHarmonics for one station")

    elevation = harmonics.recorded_elevation_m
    solution = {
        "schema": 1,
        "station": {
            "point": harmonics.point,
            "latitude_deg": float(harmonics.latitude_deg),
            "longitude_deg": float(harmonics.longitude_deg),
            "height_above_sea_m": float(harmonics.height_above_sea_m),
            "recorded_elevation_m": None if elevation is None else float(elevation),
        },
        "ocean_loading": {
            "model": harmonics.model,
            "method": harmonics.method,
            "mass_policy": harmonics.mass_policy,
            "format": _FORMAT,
            "phase": "Greenwich",
            "nodal": "FES",
            "constituents": harmonics.constituents,
            "coefficients": {
                name: [float(z.real), float(z.imag)]
                for name, z in zip(
                    harmonics.constituents, harmonics.coefficients_uGal, strict=True
                )
            },
        },
        "source_sha256": dict(harmonics.source_sha256),
    }
    document = {"solution": solution, "sha256": _digest(solution)}
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")
