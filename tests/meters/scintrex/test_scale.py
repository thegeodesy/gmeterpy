"""Residual scales on both Scintrex imports and their uncertainty sources."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.analysis import transfer_traverse
from gmeterpy.meters.scintrex import ScaleCalibration, calibrate_traverse
from gmeterpy.models import VerticalGravityProfile
from gmeterpy.survey import RelativeTraverse


@pytest.fixture
def record(traverse):
    data = RelativeTraverse(traverse("ABA"), "new", "zero tide", "log")
    cert = ScaleCalibration(
        meter=data.meter,
        configuration="field",
        certificate_id="doc",
        version="1",
        reference="line",
        valid_from="2020-01-01T01:00+01:00",
        valid_until="2020-01-01T03:00Z",
        factor=Quantity(1.02, uncertainty=0.001),
        basis="corrected",
    )
    return data, cert


def apply(data, *certs):
    return calibrate_traverse(
        data, certs, configuration="field", height=0.2 * u.m, height_datum="mark"
    )


def test_basis_and_correlation(record):
    item, cert = record
    rows = item.readings
    corrected = apply(item, cert)
    starting = apply(item, replace(cert, basis="starting"))
    assert_allclose(corrected.table.observed_ugal, rows.table.g_result * 1020)
    assert_allclose(starting.table.scale_ugal, rows.table.g * 20)
    assert_allclose(corrected.table.scale_ugal - starting.table.scale_ugal, 40)
    assert corrected.table.calibration.iloc[0] == cert.key
    assert corrected.traverse is item
    # A 19 µGal interval with two independent 2 µGal reading errors.
    change = corrected.values[1] - corrected.values[0]
    assert_allclose(change.nominal.magnitude, 1.02 * 19, atol=1e-9, rtol=0)
    assert_allclose(
        change.uncertainty.std.magnitude, np.hypot(np.sqrt(2) * 2 * 1.02, 0.019)
    )
    assert_allclose(
        (corrected.values - apply(item, cert).values).uncertainty.std.magnitude, 0
    )
    unknown = apply(item, replace(cert, factor=Quantity(1)))
    assert unknown.values.uncertainty.missing


def test_scale_before_transfer(record):
    item, cert = record
    profiles = {
        p: VerticalGravityProfile(
            (0.0, -300.0), station=p, height_datum="mark", height_range=(0, 1)
        )
        for p in "AB"
    }
    levels = transfer_traverse(
        item,
        heights={i: 0.2 * u.m for i in (1, 2, 3)},
        profiles=profiles,
        height=0.7 * u.m,
        height_datum="mark",
    )
    result = calibrate_traverse(levels, [cert], configuration="field")
    assert_allclose(
        (result.values - apply(item, cert).values).nominal.magnitude, -150.0
    )
    with pytest.raises(ValueError, match="uncalibrated"):
        apply(result, cert)
    with pytest.raises(ValueError, match="geometry"):
        apply(levels, cert)


def test_coverage_includes_rejections(record, traverse):
    item, cert = record
    rows = item.readings
    item = replace(item, readings=rows.reject(rows.ids[-1], reason="settling"))
    early = replace(cert, valid_until="2020-01-01T02:00Z")
    late = replace(cert, valid_from=early.valid_until)
    other = replace(cert, meter=(item.meter[0], "7"))
    assert apply(item, other, cert).calibration is cert
    for records in (
        [],
        [other],
        [early],
        [early, late],
        [cert, late],
        [replace(cert, configuration="lab")],
    ):
        with pytest.raises(ValueError, match="exactly one"):
            apply(item, *records)
    with pytest.raises(ValueError, match="reuses"):
        apply(item, replace(cert, contributors=rows.ids))
    with pytest.raises(ValueError, match="pre-drift"):
        apply(replace(item, readings=traverse("ABA", header=True)), cert)


def test_record_validation(record):
    _, cert = record
    for change in [
        dict(factor=Quantity.exact(-1)),
        dict(factor=Quantity.exact([1])),
        dict(factor=Quantity(2 * u.mm)),
        dict(reference=" "),
        dict(valid_from=cert.valid_until),
        dict(valid_until="today"),
        dict(meter="cg5"),
        dict(basis="auto"),
        dict(contributors="one"),
        dict(contributors=["one", "one"]),
    ]:
        with pytest.raises(ValueError):
            replace(cert, **change)


def test_resolved_history(record):
    item, cert = record
    rows = item.readings
    line = rows.table.iloc[0]
    overlap = replace(
        cert, valid_from="2020-01-01T00:20Z", valid_until="2020-01-01T00:30Z"
    )
    with pytest.raises(ValueError, match="exactly one"):
        apply(item, cert, overlap)
    with pytest.raises(ValueError, match="reuses"):
        apply(item, replace(cert, source_rows=[(line.source, line.source_line)]))
    with pytest.raises(ValueError, match="scale"):
        apply(
            replace(item, readings=replace(rows, active_corrections=("c_calibr",))),
            cert,
        )


def test_physical_history_checks_approved_issue_and_continuity(record):
    from gmeterpy.survey import InstrumentConfiguration, InstrumentHistory

    item, cert = record
    config = InstrumentConfiguration(
        name="field",
        valid_from=cert.valid_from,
        valid_until=cert.valid_until,
        continuity="new",
        event="deployment",
        location="camp",
        label="unit",
        reference="log",
        calibrations=(("scale", "007", "field", "doc", "1"),),
    )
    meter = InstrumentHistory("M1", *item.meter, [config])
    calibrated = apply(item, cert)

    assert item.instrument_configuration(meter) == config
    assert calibrated.instrument_configuration(meter) == config
    with pytest.raises(ValueError, match="serial"):
        item.instrument_configuration(replace(meter, serial="7"))
    with pytest.raises(ValueError, match="continuity"):
        replace(item, continuity="old").instrument_configuration(meter)
    with pytest.raises(ValueError, match="approved"):
        apply(item, replace(cert, version="2")).instrument_configuration(meter)
    with pytest.raises(ValueError, match="configuration"):
        item.instrument_configuration(
            replace(
                meter,
                configurations=[
                    replace(config, valid_until=item.readings.table.utc.max())
                ],
            )
        )
