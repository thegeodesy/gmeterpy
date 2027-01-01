"""Tide gauge observations and Greenwich water-level constants."""

import csv
from hashlib import sha256

import numpy as np
import pytest
from thegeodesy.referencing import Epoch

from gmeterpy.models._iers import installed_orientation
from gmeterpy.models.ocean_loading import _gauge
from gmeterpy.models.ocean_loading._gauge import gauge_heights
from gmeterpy.models.ocean_loading._harmonics import MAJOR
from gmeterpy.models.ocean_loading._prediction import _fes_arguments

CONSTANTS = "constituent,amplitude_m,greenwich_lag_deg\n"
OBSERVATIONS = "time_utc,water_level_m\n"


def test_gauge_constants_are_complex_metres(tmp_path, monkeypatch):
    monkeypatch.setattr(
        _gauge, "fit_constituents", lambda *a, **kw: pytest.fail("unexpected fit")
    )
    path = tmp_path / "harbour.csv"
    data = (CONSTANTS + "m2,0.25,90\nK1,1,270\nQ1,0,0\n").encode("utf-8-sig")
    path.write_bytes(data)

    heights, _, sources = gauge_heights(path)

    assert heights == pytest.approx({"M2": -0.25j, "K1": 1j, "Q1": 0j})
    assert dict(sources) == {"tide_gauge.csv": sha256(data).hexdigest()}


def test_fit_gapped_utc_record_with_datum_trend_and_other_tides(tmp_path):
    # Use more than one QR block, with a gap, an annual line next to the
    # diurnals and a long wave whose coefficient must stay in the atlas.
    hours = np.delete(np.arange(9000), np.s_[3100:3270])
    time = Epoch.from_mjd(58849 + hours / 24, scale="utc")
    table = installed_orientation(time, "final", component="ut1")
    expected = {"M2": 0.6 - 0.3j, "O1": 0.05j, "K1": -0.12}
    waves = {**expected, "S1": 0.2j, "MF": 0.3, "M4": -0.02j}
    rotation = table.rotation(time)
    u, f, g = _fes_arguments(rotation.mjd, rotation.tt_minus_ut1 / 86400, tuple(waves))
    tide = sum(
        f[:, i] * abs(z) * np.cos(np.deg2rad(g[:, i]) + u[:, i] + np.angle(z))
        for i, z in enumerate(waves.values())
    )
    levels = 4.3 + 0.00003 * hours + tide
    path = tmp_path / "hourly.csv"
    with path.open("w", encoding="utf-8") as stream:
        stream.write(OBSERVATIONS)
        for stamp, level in zip(time.isoformat(), levels, strict=True):
            stream.write(f"{stamp}Z,{level}\n")

    heights, method, sources = gauge_heights(path)

    # Independent dense layout: pair each cosine with its positive sine
    # and put the datum and trend last. The lag convention negates sine.
    phase, factor, greenwich = _fes_arguments(
        rotation.mjd, rotation.tt_minus_ut1 / 86400, _gauge._FIT
    )
    angles = np.deg2rad(greenwich) + phase
    pairs = np.stack((factor * np.cos(angles), factor * np.sin(angles)), axis=2)
    design = np.column_stack(
        (pairs.reshape(len(hours), -1), np.ones(len(hours)), hours / (24 * 365.25))
    )
    dense, _, rank, _ = np.linalg.lstsq(design, levels, rcond=1e-3)
    assert rank == 64
    constants = dict(zip(_gauge._FIT, dense[:-2:2] - 1j * dense[1:-2:2], strict=True))

    with path.open(encoding="utf-8") as stream:
        rows = csv.reader(stream)
        next(rows)
        smaller, description, digest = _gauge._fit_levels(rows, block_size=997)

    assert description == method
    assert digest == table.final.source_sha256
    # Allow repeated QR rounding well below one micrometre.
    for fitted in (heights, smaller):
        np.testing.assert_allclose(
            [fitted[name] for name in MAJOR],
            [constants[name] for name in MAJOR],
            atol=1e-10,
            rtol=0,
        )
    assert tuple(heights) == MAJOR
    for name, value in heights.items():
        assert value == pytest.approx(expected.get(name, 0j), abs=1e-10)
    assert "8830 levels" in method and "final IERS B" in method
    assert dict(sources)["iers_b"] == table.final.source_sha256
    assert dict(sources)["tide_gauge.csv"] == sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("time,level\n", "CSV header"),
        (CONSTANTS, "at least one"),
        (CONSTANTS + "M2,1,2\nm2,1,2", "duplicate"),
        (CONSTANTS + "MM,1,2", "Unsupported"),
        (CONSTANTS + "Mf,1,2", "Unsupported"),
        (CONSTANTS + "SSA,1,2", "Unsupported"),
        (CONSTANTS + "M2,1", "three fields"),
        (CONSTANTS + "M2,-1,2", "amplitude"),
        (CONSTANTS + "M2,inf,2", "amplitude"),
        (CONSTANTS + "M2,1,720", "lag"),
        (CONSTANTS + "M2,1,nan", "lag"),
        (CONSTANTS + 'M2,"1,2', "Invalid tide gauge CSV"),
        (OBSERVATIONS + "2020-01-01T00:00:00,2", "UTC"),
        (OBSERVATIONS + "2020-01-01Z,2", "UTC"),
        (OBSERVATIONS + "2020-01-01T10:52:60Z,2", "UTC"),
        (OBSERVATIONS + "2020-01-01T23:60Z,2", "UTC"),
        (OBSERVATIONS + "2020-01-01T12:00:00.1234567891Z,2", "UTC"),
        (OBSERVATIONS + "2020-04-05T23:03Z,2\n2020-04-05T23:03:00Z,3", "increasing"),
        (OBSERVATIONS + "2016-12-31T23:59:60Z,2", "365 days"),
        (OBSERVATIONS + "2020-01-01T00:00:00Z,nan", "finite"),
        (OBSERVATIONS + "2020-01-01T00:00:00Z,2", "365 days"),
        (OBSERVATIONS + "2020-01-01T00:00:00Z,2\n" * 2, "increasing"),
        (OBSERVATIONS + "1961-01-01T00:00:00Z,1", "coverage"),
    ],
)
def test_reject_ambiguous_or_incomplete_gauge_data(tmp_path, text, message):
    path = tmp_path / "invalid.csv"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        gauge_heights(path)


def test_daily_samples_cannot_separate_the_tides(tmp_path):
    dates = Epoch.from_mjd(58849 + np.arange(400), scale="utc")
    path = tmp_path / "daily.csv"
    path.write_text(OBSERVATIONS + "".join(f"{t}Z,1\n" for t in dates.isoformat()))

    with pytest.raises(ValueError, match="cannot separate"):
        gauge_heights(path)


def test_gauge_relative_rank_cutoff():
    # Two nuisance columns and one wave. At equality the design condition
    # number is 1000 and the smaller quadrature must be rejected.
    reduced = np.diag([1.0, 1.0, 1.0, 1e-3, 0.0])
    reduced[:4, -1] = [2.0, -3.0, 4.0, 0.005]
    with pytest.raises(ValueError, match="cannot separate"):
        _gauge._solve(reduced)

    reduced[3, 3] = 0.002
    np.testing.assert_allclose(_gauge._solve(reduced), [4 + 2.5j], atol=1e-14, rtol=0)
