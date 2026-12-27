"""Portable unit records for gravity values, heights and sensor inputs."""

import json

import numpy as np
import pytest

import gmeterpy.units as u
from gmeterpy.io._units import read_unit, unit_record


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        (u.one, ""),
        (u.E, "E"),
        (u.deg_C, "deg_C"),
        (u.ct, "ct"),
        (u.adu, "adu"),
        (u.pix, "pix"),
        (u.cds.mmHg, "mmHg"),
        (u.uGal, "uGal"),
        (u.mGal, "mGal"),
        (u.m, "m"),
        (u.uGal / u.cds.mmHg, {"scale": 1.0, "powers": [["mmHg", -1], ["uGal", 1]]}),
        (u.Unit(1e-5 * u.cds.mmHg), {"scale": 1e-5, "powers": [["mmHg", 1]]}),
        (u.Unit(1e-9 / u.s**2), {"scale": 1e-9, "powers": [["s", -2]]}),
        (u.uGal * u.s**0.5, {"scale": 1.0, "powers": [["s", 0.5], ["uGal", 1]]}),
        (u.GHz, {"scale": 1e9, "powers": [["s", -1]]}),
    ],
)
def test_physical_unit_tokens(unit, expected):
    record = json.loads(json.dumps(unit_record(unit), allow_nan=False))
    assert record == expected
    decoded = read_unit(record)
    assert decoded == unit
    assert unit_record(decoded) == record


@pytest.mark.parametrize(
    "bad",
    [
        "m / s",
        "unknown",
        {},
        {"scale": 0, "powers": []},
        {"scale": True, "powers": []},
        {"scale": np.inf, "powers": []},
        {"scale": 1, "powers": [["m", 1], ["m", 1]]},
        {"scale": 1, "powers": [["m", 1], ["cm", -1]]},
        {"scale": 1, "powers": [["", 2]]},
        {"scale": 1, "powers": [["kg", False]]},
        {"scale": 1, "powers": [["m", 0]]},
        {"scale": 1, "powers": [["unknown", 1]]},
        {"scale": 1, "powers": [["s"]]},
    ],
)
def test_invalid_records_do_not_fall_back_to_a_unit_parser(bad):
    with pytest.raises(ValueError, match="unit"):
        read_unit(bad)


def test_unrepresentable_unit_is_not_silently_made_dimensionless():
    with pytest.raises(ValueError, match="Unsupported physical unit"):
        unit_record(u.def_unit("unregistered_sensor_count"))
