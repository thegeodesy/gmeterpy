"""External span calibration from independent ABA and BAB traverses."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.analysis import LineControl, fit_calibration_line
from gmeterpy.meters.scintrex import ScintrexCG5, ScintrexCG6, calibrate_traverse
from gmeterpy.survey import RelativeSurvey, RelativeTraverse


@pytest.fixture
def line(export_file):
    def traverse(model, start, span, error=2, reverse=False):
        points = "BAB" if reverse else "ABA"
        slope = 3 - start
        levels = [0, (-span if reverse else span) + slope, 2 * slope]
        rows = [
            (p, i + start, 100 + start + levels[i] / 1000) for i, p in enumerate(points)
        ]
        source = export_file(rows, meter=model, use_drift=False).native
        readings = source.observations(
            loop=str(start),
            utc_offset=0 * u.h,
            uncertainty=error / np.sqrt(1.5) * u.uGal,
        )
        return RelativeTraverse(
            readings.assign(reason="line"), str(start), "zero tide", "new zero"
        )

    return traverse


@pytest.fixture
def control():
    return LineControl(
        start="A",
        end="B",
        gravity=Quantity(10.01 * u.mGal, uncertainty=4 * u.uGal),
        height=20 * u.cm,
        height_datum="mark",
        tide_system="zero tide",
        reference="synthetic standard",
    )


def adjust(control, *items, weighting="uncertainty"):
    survey = RelativeSurvey(items, "test")
    return fit_calibration_line(
        survey,
        control,
        configurations=dict.fromkeys(survey.meters, "field"),
        drift="linear",
        weighting=weighting,
    )


def test_two_meters_share_control(line, control):
    a = line(ScintrexCG5, 0, 9998.5)
    b = line(ScintrexCG6, 1, 10019, 3)
    c = line(ScintrexCG5, 4, 10001.5)
    d = line(ScintrexCG6, 5, 10021, 3, reverse=True)
    fit = adjust(control, b, c, d, a)

    means = np.array([10000.0, 10020.0])
    # ABA cancels drift. Each independent interval has variance 1.5 times reading variance.
    expected = 16 / np.outer(means, means) + np.diag([2, 4.5]) * 10010**2 / means**4
    assert_allclose(fit.factors.nominal.magnitude, 10010 / means, atol=1e-13, rtol=0)
    assert_allclose(fit.covariance().magnitude, expected, atol=1e-19, rtol=0)
    assert_allclose(fit.table.residual_ugal, [-1.5, -1, 1.5, 1], atol=1e-9, rtol=0)
    assert fit.dof == 2
    assert fit.chi_square == pytest.approx(1.125 + 2 / 9)
    assert_allclose(
        [x.drift_rate.nominal.magnitude for x in fit.loops], [3, 2, -1, -2], atol=1e-9
    )

    def record(meter):
        return fit.certificate(
            meter,
            certificate_id="scale",
            version="1",
            valid_from="2020-01-01",
            valid_until="2020-01-02",
        )

    cert = record(a.meter)
    assert set(cert.contributors) == set(a.readings.ids + c.readings.ids)
    assert_allclose(
        cert.factor.covariance(record(b.meter).factor).magnitude, expected[0, 1]
    )
    options = dict(configuration="field", height=0.2 * u.m, height_datum="mark")
    with pytest.raises(ValueError, match="reuses"):
        calibrate_traverse(a, [cert], **options)

    held = line(ScintrexCG5, 9, 10000.0)
    y = calibrate_traverse(held, [cert], **options).values
    interval = y[1] - (y[0] + y[2]) / 2
    assert_allclose(interval.nominal.magnitude, 10010, atol=1e-8, rtol=0)
    assert_allclose(
        (interval - control.gravity).uncertainty.std.magnitude, np.sqrt(4 + 2) * 1.001
    )


def test_line_requires_control_and_direction(line, control):
    a = line(ScintrexCG5, 0, 10000)
    fit = adjust(control, a, weighting="equal")
    assert fit.chi_square is None
    assert fit.dof == 0
    for key, value in [
        ("end", "A"),
        ("gravity", Quantity.exact(0 * u.uGal)),
        ("height", 0),
    ]:
        with pytest.raises(ValueError):
            replace(control, **{key: value})
    with pytest.raises(ValueError, match="control"):
        adjust(None, a)
    with pytest.raises(ValueError, match="direction"):
        adjust(replace(control, gravity=-control.gravity), a)
    with pytest.raises(ValueError, match="end mark"):
        adjust(replace(control, end="C"), a)
    with pytest.raises(ValueError, match="zeros"):
        adjust(control, a, replace(line(ScintrexCG5, 4, 9995), continuity=a.continuity))
    with pytest.raises(ValueError, match="tide"):
        adjust(replace(control, tide_system="different"), a)
    with pytest.raises(ValueError, match="independent"):
        adjust(replace(control, gravity=fit.intervals[0]), a)
