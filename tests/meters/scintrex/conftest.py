"""Paired exports with identical starting indications in mGal."""

from datetime import datetime, timedelta

import pytest

from gmeterpy.meters.scintrex import ScintrexCG5, ScintrexCG6


@pytest.fixture(params=[ScintrexCG5, ScintrexCG6], ids=["cg5", "cg6"])
def export_file(request, tmp_path):
    """Write synthetic exported observations and read with the selected model."""
    meter = request.param

    def read(rows, *, rate=0.0, offset=0, serial="007", **options):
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
            stamp = datetime(2020, 1, 1) + timedelta(hours=hour)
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
