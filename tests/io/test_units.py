"""Portable unit records for gravity values, heights and sensor inputs."""

import json
import zipfile
from io import BytesIO
from uuid import uuid4

import numpy as np
import pytest
from thegeodesy import u
from thegeodesy.metrology import Quantity, QuantityState, Source, SourceRegistry

from gmeterpy.io._units import read_unit, unit_record


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        (u.dimensionless, ""),
        (u.E, "E"),
        (u.degC, "deg_C"),
        (u.count, "ct"),
        (u.pixel, "pix"),
        (u.mmHg, "mmHg"),
        (u.uGal, "uGal"),
        (u.mGal, "mGal"),
        (u.m, "m"),
        (u.uGal / u.mmHg, {"scale": 1.0, "powers": [["mmHg", -1], ["uGal", 1]]}),
        (u.uGal * u.s**0.5, {"scale": 1.0, "powers": [["s", 0.5], ["uGal", 1]]}),
        (u.GHz, {"scale": 1e9, "powers": [["s", -1]]}),
    ],
)
def test_physical_unit_tokens(unit, expected):
    record = json.loads(json.dumps(unit_record(unit), allow_nan=False))
    assert record == expected
    decoded = read_unit(record)
    assert u.Quantity(1, decoded).m_as(unit) == 1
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
    u.define("unregistered_sensor_count = [unregistered_sensor_count]")
    with pytest.raises(ValueError, match="Unsupported physical unit"):
        unit_record(u.unregistered_sensor_count)
    with pytest.raises(ValueError, match="Unsupported physical unit"):
        unit_record(u.degF)


@pytest.mark.parametrize(
    ("text", "record"),
    [
        ("", ""),
        ("ct", "ct"),
        ("ph", "ph"),
        ("deg_C", "deg_C"),
        ("%", "percent"),
        ("100 cm", {"scale": 100, "powers": [["cm", 1]]}),
        ("1e-05 mmHg", {"scale": 1e-5, "powers": [["mmHg", 1]]}),
        ("100000 uGal / mmHg", {"scale": 1e5, "powers": [["mmHg", -1], ["uGal", 1]]}),
        ("1e-09 / s2", {"scale": 1e-9, "powers": [["s", -2]]}),
        ("uGal s(1/2)", {"scale": 1, "powers": [["s", 0.5], ["uGal", 1]]}),
        ("uGal / (m s2)", {"scale": 1, "powers": [["m", -1], ["s", -2], ["uGal", 1]]}),
    ],
)
def test_historical_wire_spellings(text, record):
    from gmeterpy.io._unit_text import legacy_record, network_unit_text

    assert legacy_record(text) == record
    assert network_unit_text(record) == text
    assert unit_record(read_unit(record)) == record


@pytest.mark.parametrize(
    "text",
    [
        "m / ",
        "1 / ()",
        "s(1/0)",
        "0 cm",
        "m m",
        "m0",
        "m / s / s",
        "unknown",
        "m + s",
        "1e999 s",
    ],
)
def test_historical_unit_validation(text):
    from gmeterpy.io._unit_text import legacy_record

    with pytest.raises(ValueError, match="unit"):
        read_unit(legacy_record(text))


def test_detector_signals_are_not_physical_abbreviations():
    tokens = (
        "ct",
        "adu",
        "pix",
        "ph",
        "electron",
        "DN",
        "chan",
        "bin",
        "bit",
        "beam",
        "vox",
    )
    units = [read_unit(token) for token in tokens]

    assert len(set(units)) == len(tokens)
    for unit, token in zip(units, tokens, strict=True):
        assert unit_record(unit) == token
        assert read_unit(unit_record(unit / u.s)) == unit / u.s

    assert read_unit("ct") == u.count
    assert not read_unit("ct").is_compatible_with(u.kg)
    assert not read_unit("ph").is_compatible_with(u.s)
    assert u.ct == u.carat and u.ph == u.picohour
    assert unit_record(u.ct) != "ct" and unit_record(u.ph) != "ph"


def test_pressure_coefficient_cancels_native_scale_and_retains_common_error():
    pressure = read_unit({"scale": 1e-5, "powers": [["mmHg", 1]]})
    coefficient = read_unit({"scale": 1e5, "powers": [["mmHg", -1], ["uGal", 1]]})
    gauge = Quantity(0 * pressure, uncertainty=0.1, name="gauge")
    values = Quantity.exact([2, 5] * pressure) + gauge

    correction = (values * (3 * coefficient)).to(u.uGal)

    assert u.Quantity(1, pressure).m_as(u.mmHg) == 1e-5
    assert u.Quantity(1, coefficient).m_as(u.uGal / u.mmHg) == 1e5
    np.testing.assert_array_equal(correction.nominal.magnitude, [6, 15])
    # Three times a common 0.1-unit offset gives the same 0.3 µGal
    # error on each observation. Allow a few float64 rounding steps.
    np.testing.assert_allclose(
        correction.covariance(correction).m_as(u.uGal**2), 0.09, rtol=1e-15, atol=0
    )
    assert (correction[1] - correction[0]).uncertainty.std.magnitude == 0


def test_converted_pressure_keeps_the_unresolved_source_across_archives(tmp_path):
    from gmeterpy.io import _gabl

    source = Quantity(1 * u.mmHg, name="barometer")
    native = tmp_path / "native.gabl"
    converted = tmp_path / "converted.gabl"
    _gabl.save(native, "sample", source, overwrite=False)
    _gabl.save(converted, "sample", source.to(u.Pa), overwrite=False)

    sources = SourceRegistry()
    a = _gabl.load(native, "sample", sources=sources)
    b = _gabl.load(converted, "sample", sources=sources)

    assert QuantityState.capture(b).origin.nominal.units == u.mmHg
    assert b.nominal.units == u.Pa
    assert b.uncertainty.missing == ("barometer",)
    assert (a - b).uncertainty.std.magnitude == 0
    assert (b - a).uncertainty.std.magnitude == 0


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_old_signed_responses_have_no_conversion_origin(version):
    from gmeterpy.io import _gabl

    source = Source("sensor", True, (uuid4(), "sensor", False))
    readings = Quantity.from_responses([20, 30] * u.uGal, {source: [[3, -1], [0, 2]]})
    with zipfile.ZipFile(BytesIO(), "w") as archive:
        record = _gabl._Writer(archive).pack(readings)
        fields = dict(record[1][2][1])
        del fields["origin"]
        if version < 4:
            # The original physical record also stored optional metadata.
            fields["nominal"].append(None)
        record[1][2][1] = list(fields.items())

        reader = _gabl._Reader(archive, SourceRegistry(), version)
        restored = reader.unpack(json.loads(json.dumps(record)))

    assert QuantityState.capture(restored).origin is None
    np.testing.assert_array_equal(
        restored.covariance(readings).m_as(u.uGal**2), [[10, -2], [-2, 4]]
    )
