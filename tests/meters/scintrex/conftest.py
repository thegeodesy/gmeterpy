"""Paired exports with identical starting indications in mGal."""

from datetime import datetime, timedelta

import pytest
from astropy import units as u

from gmeterpy.meters.scintrex import ScintrexCG5, ScintrexCG6


@pytest.fixture(params=[ScintrexCG5, ScintrexCG6], ids=["cg5", "cg6"])
def export_file(request, tmp_path):
    """Write synthetic exported observations and read with the selected model."""
    default_meter = request.param

    def read(rows, *, rate=0.0, offset=0, serial="007", meter=default_meter, **options):
        if meter is ScintrexCG5:
            header = (
                f"/ Instrument S/N: {serial}\n/ Drift: {rate}\n"
                "/ DriftTime Start: 00:00:00\n/ DriftDate Start: 2020-01-01\n"
                f"/ Tide Correction: YES\n/ GMT DIFF.: {offset}"
            )
        else:
            header = (
                f"/ Instrument Serial Number: {serial}\n/ Drift Rate: {rate}\n"
                "/ Drift Zero Time: 2020-01-01"
            )
        lines = [header, ""]
        for code, hour, gravity in rows:
            stamp = datetime(2020, 1, 1) + timedelta(hours=float(hour))
            day, time = str(stamp).split()
            if meter is ScintrexCG5:
                reported = gravity + 2 - round(hour * rate / 24, 4)
                line = (
                    f"1 {code} 20 {reported:.10f} .001 1 2 25 2 60 3 "
                    f"{time} 0.5 .1 {day}"
                )
            else:
                line = (
                    f"{code} {day} {time} {gravity + 2:.10f} 1 .008 .001 "
                    f"{gravity} 1 2 25 2 3 -3 -8 60 0 45 12 100 -- -- -- 01011"
                )
            lines.append(line)

        path = tmp_path / "readings.dat"
        path.write_text("\n".join(lines), encoding="ascii")
        return meter(path, **options)

    return read


@pytest.fixture
def traverse(export_file):
    """An arbitrary meter zero, three point levels and a rising indication."""

    def make(
        points="ABCCBA", *, hours=None, noise=None, errors=2 * u.uGal, header=False
    ):
        hours = range(len(points)) if hours is None else hours
        noise = [0] * len(points) if noise is None else noise
        offsets = {"A": 0, "B": 17, "C": -23}
        rows = [
            (p, h, 100 + (offsets[p] + 2 * h + e) / 1000)
            for p, h, e in zip(points, hours, noise, strict=True)
        ]
        meter = export_file(rows, use_drift=header)
        obs = meter.native.observations(
            loop="line", utc_offset=0 * u.h, uncertainty=errors
        )
        return obs.assign(reason="Field log")

    return make


@pytest.fixture
def prepared(export_file):
    """Build a calibrated traverse from prespecified synthetic indications in µGal."""
    from gmeterpy.meters.scintrex import ScaleCalibration, calibrate_traverse
    from gmeterpy.survey import RelativeTraverse
    from gmeterpy.uncertainty import Quantity

    def make(
        points,
        values,
        *,
        meter=ScintrexCG5,
        serial="007",
        loop="west",
        state="one",
        start=0,
        error=1 * u.uGal,
        scale=None,
        tide="zero tide",
        level=0.2 * u.m,
        datum="mark",
        offset=100.0,
        reject=(),
        reverse=False,
        starts=(),
    ):
        data = [
            (p, start + i, offset + g / 1000)
            for i, (p, g) in enumerate(zip(points, values, strict=True))
        ]
        raw = export_file(data, meter=meter, serial=serial, use_drift=False).native
        obs = raw.observations(loop=loop, utc_offset=0 * u.h, uncertainty=error)
        obs = obs.assign(starts=[obs.ids[i] for i in starts], reason="log")
        if reject:
            obs = obs.reject([obs.ids[i] for i in reject], reason="trial")
        if reverse:
            obs = obs.take(obs.ids[::-1])
        t = RelativeTraverse(obs, state, tide, "record")
        c = ScaleCalibration(
            meter=t.meter,
            configuration="demo",
            certificate_id="standard",
            version="1",
            reference="synthetic",
            valid_from="2020-01-01",
            valid_until="2021-01-01",
            factor=Quantity.exact(1.0) if scale is None else scale,
            basis="corrected",
        )
        return calibrate_traverse(
            t, [c], configuration="demo", height=level, height_datum=datum
        )

    return make
