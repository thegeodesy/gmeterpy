"""Independent clock controls for the pressure archive and orientation inputs."""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
from astropy.time import Time
from thegeodesy import u
from thegeodesy.metrology import Quantity, SourceRegistry
from thegeodesy.referencing import Epoch, epoch_record

from gmeterpy.io import _gabl
from gmeterpy.meters.gabl import GABLRevision, PressureSeries
from gmeterpy.models._earth_orientation import EarthOrientation
from gmeterpy.models.ocean_loading._prediction import _time_scales


def test_original_pressure_record_at_leap_second():
    # Format 5 stored two JD parts and the original scale. Midnight UTC
    # on 2017-01-01 was 00:00:37 TAI. Bracket the leap instant by 1 ns.
    values = Quantity([998.0, 1002.0] * u.hPa, uncertainty=[0.2, 0.4])
    sensor = values + Quantity(0 * u.hPa, uncertainty=0.1)
    with ZipFile(BytesIO(), "w") as archive:
        pack = _gabl._Writer(archive).pack
        record = [
            "pressure",
            pack(np.array([2457755.0, 2457755.0])),
            pack(-0.5 + np.array([35.999999999, 36.000000001]) / 86400),
            "tai",
            "isot",
            9,
            pack(sensor),
            pack(("left", "right")),
            "roof",
        ]
        series = _gabl._Reader(archive, SourceRegistry(), 5).unpack(record)

    times = Epoch.from_iso(
        ["2016-12-31T23:59:60", "2016-12-31T23:59:59.999999999"], scale="utc"
    )
    aligned = series.align(times, max_gap=2 * u.ns)

    assert series.time.scale == "tai"
    assert series.time.precision == 9
    assert series.sample_ids == ("left", "right")
    np.testing.assert_array_equal(aligned.nominal.m_as(u.hPa), [1000, 998])
    # A half-weight per endpoint plus the same gauge error on both rows.
    np.testing.assert_allclose(
        aligned.covariance(aligned).m_as(u.hPa**2),
        [[0.06, 0.03], [0.03, 0.05]],
        rtol=2e-15,
    )
    with pytest.raises(ValueError, match="max_gap"):
        series.align(times, max_gap=1 * u.ns)


def test_pressure_epoch_record_preserves_clock_history_and_detects_damage():
    times = Epoch.from_iso(
        ["2016-12-31T23:59:60.123456789", "2017-01-01"], scale="utc"
    ).to_scale("tt")
    series = PressureSeries(times, [999, 1001] * u.hPa)
    with ZipFile(BytesIO(), "w") as archive:
        record = _gabl._Writer(archive).pack(series)
        reader = _gabl._Reader(archive, SourceRegistry(), 6)

        restored = reader.unpack(record)

        assert epoch_record(restored.time) == epoch_record(times)
        record[1]["jd2"][0] += 1e-10
        with pytest.raises(ValueError, match="Damaged epoch"):
            reader.unpack(record)


def test_continuous_rotation_across_utc_step():
    # A synthetic constant UT1 minus TAI of -36.4 s on both sides.
    table = EarthOrientation(
        mjd=np.arange(57753, 57756),
        days=np.arange("2016-12-31", "2017-01-03", dtype="datetime64[D]"),
        x=np.zeros(3),
        y=np.zeros(3),
        ut1_utc=np.array([-0.4, 0.6, 0.6]),
        tai_utc=np.array([36, 37, 37]),
        source_sha256="0" * 64,
        data_version="synthetic",
    )
    epochs = Time(
        [
            "2017-01-01T00:00:00",
            "2016-12-31T23:59:60.5",
            "2016-12-31T23:59:59",
            "2017-01-01T00:00:00",
        ]
    )

    mjd, delta = _time_scales(epochs, table)

    # Two float64 MJD increments allow the conversion and final subtraction.
    np.testing.assert_allclose(
        mjd - 57754,
        np.array([0.6, 0.1, -1.4, 0.6]) / 86400,
        rtol=0,
        atol=2 * np.spacing(57754.0),
    )
    np.testing.assert_allclose(delta * 86400, 68.584, rtol=3e-16)


def test_pressure_clock_and_review_survive_restore(fitted_project, tmp_path):

    stamps = Epoch.from_iso(["2025-01-01T00:00:37", "2025-01-01T00:00:48"], scale="tai")
    pressure = PressureSeries(
        stamps,
        Quantity([749.0, 751.0] * u.mmHg, uncertainty=[0.1, 0.2]),
        sample_ids=("start", "end"),
    )
    path = tmp_path / "survey.gabl"
    revision = fitted_project.snapshot().revise_pressure(
        pressure, max_gap=11 * u.s, reason="External pressure"
    )
    revision.save(path)

    restored = GABLRevision.load(path)
    project = restored.project

    assert epoch_record(project.pressure_series.time) == epoch_record(stamps)
    weights = np.repeat(np.arange(12) / 11, 2)
    np.testing.assert_array_equal(
        project.data.pres, 749 * (1 - weights) + 751 * weights
    )
    assert restored.estimate().input_ids == revision.estimate().input_ids
    np.testing.assert_array_equal(
        restored.estimate().weights, revision.estimate().weights
    )
    assert restored.gravity == revision.gravity
    assert (
        restored.estimate()
        .compare(revision.estimate())
        .uncertainty_budget.std.magnitude
        == 0
    )
