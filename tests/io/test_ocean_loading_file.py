"""Read and write checksummed station harmonics independently of an atlas."""

import json
from hashlib import sha256

import pytest
from astropy.time import Time

from gmeterpy.io import read_ocean_loading, write_ocean_loading
from gmeterpy.models.ocean_loading import OceanLoadingHarmonics, ocean_loading


@pytest.fixture
def station():
    return OceanLoadingHarmonics(
        point="A",
        latitude_deg=48,
        longitude_deg=15,
        height_above_sea_m=249.75,
        recorded_elevation_m=250,
        model="Synthetic",
        method="Example",
        mass_policy="native",
        constituents=("M2", "K1"),
        coefficients_uGal=(1.25 - 0.75j, -0.4 + 0.2j),
        source_sha256=(("atlas", "a" * 64),),
    )


def _write(path, solution):
    encoded = json.dumps(solution, sort_keys=True, separators=(",", ":")).encode()
    body = {"solution": solution, "sha256": sha256(encoded).hexdigest()}
    path.write_text(json.dumps(body, sort_keys=True))


def test_station_file_round_trip(station, tmp_path):
    path = tmp_path / "station.json"
    write_ocean_loading(path, station)
    with pytest.raises(FileExistsError):
        write_ocean_loading(path, station)

    data = json.loads(path.read_text())
    assert data["solution"]["ocean_loading"]["coefficients"]["M2"] == [1.25, -0.75]

    # Sorting keys changes the mapping order, not the declared wave order.
    data["solution"]["solid_earth"] = "independent"
    _write(path, data["solution"])
    saved = read_ocean_loading(path)
    epoch = Time("2020-06-01T12:00:00")
    result = ocean_loading(epoch, saved)

    assert saved.constituents == station.constituents
    assert saved.coefficients_uGal == station.coefficients_uGal
    assert saved.recorded_elevation_m == station.recorded_elevation_m
    assert result == ocean_loading(epoch, station)
    assert result.info.meta["solution_sha256"] == json.loads(path.read_text())["sha256"]
    assert result.info.meta["source_sha256"] == {"atlas": "a" * 64}


def test_reject_corruption_and_duplicate_keys(station, tmp_path):
    path = tmp_path / "station.json"
    write_ocean_loading(path, station)
    content = path.read_text()

    path.write_text(content.replace("1.25", "2.25"))
    with pytest.raises(ValueError, match="checksum"):
        read_ocean_loading(path)

    path.write_text(content.replace('"M2":', '"M2": [0, 0], "M2":'))
    with pytest.raises(ValueError, match="Duplicate"):
        read_ocean_loading(path)


@pytest.mark.parametrize(
    "key, value",
    [
        ("format", "amplitude and phase in millimetres"),
        ("phase", "local"),
        ("nodal", "OTIS"),
        ("constituents", ["M2"]),
        ("constituents", ["M2", "K1", "M2"]),
        ("coefficients", {"M2": [1, 0]}),
        ("coefficients", {"M2": [1, True], "K1": [1, 2]}),
        ("coefficients", {"M2": [1], "K1": [1, 2]}),
    ],
)
def test_reject_invalid_solution_with_valid_checksum(tmp_path, station, key, value):
    path = tmp_path / "station.json"
    write_ocean_loading(path, station)
    solution = json.loads(path.read_text())["solution"]
    solution["ocean_loading"][key] = value
    _write(path, solution)

    with pytest.raises(ValueError):
        read_ocean_loading(path)


def test_reject_unknown_schema_and_missing_fields(tmp_path):
    path = tmp_path / "station.json"
    for solution in ({"schema": True}, {"schema": 2}, {"schema": 1}):
        _write(path, solution)
        with pytest.raises(ValueError):
            read_ocean_loading(path)
