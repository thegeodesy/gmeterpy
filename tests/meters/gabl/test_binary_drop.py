"""Recover gravity from synthetic GABL binary drops."""

import struct
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy import units as u

from gmeterpy.cli import gabl
from gmeterpy.meters.freefall.drop import FreeFallDrop
from gmeterpy.meters.gabl import corrections
from gmeterpy.meters.gabl.core import GABLProject
from gmeterpy.meters.gabl.parser import load_from_path, read_binary_drop

GRAVITY = 9.81  # m/s², positive downwards
VELOCITY = 0.45  # m/s at the first crossing
TICK = 1 / (150_000_000 * 256)  # seconds


def write_drop(path, *, gravity=GRAVITY, elapsed=0, rng=None):
    """Write a drop and return the unquantised trajectory in SI units."""
    count = 5702
    divider = 250
    wavelength_um = 0.532
    distance = np.arange(count) * (divider * wavelength_um * 1e-6 / 2)
    # Solve z = v₀ t + g t² / 2 without subtracting nearly equal speeds.
    velocity = VELOCITY if rng is None else rng.normal(VELOCITY, 0.01)
    time = 2 * distance / (velocity + np.sqrt(velocity**2 + 2 * gravity * distance))
    if rng is not None:
        # Convert a 3 nm, 30 Hz displacement to a first-order crossing delay
        # at the local speed, then add independent 0.2 ns timing jitter.
        phase = rng.uniform(0, 2 * np.pi)
        displacement = 3e-9 * np.sin(2 * np.pi * 30 * time + phase)
        time += displacement / (velocity + gravity * time)
        time += rng.normal(0, 0.2e-9, count)
        time -= time[0]

    # The fine byte measures how far the crossing precedes the next clock edge.
    ticks = np.rint(time / TICK).astype(np.int64)
    coarse = (ticks + 255) // 256
    fine = coarse * 256 - ticks
    assert np.ptp(fine) == 255  # Full range for the reader's fine normalisation.
    assert coarse[-1] // (1 << 24) == 2  # Two 24-bit counter rollovers.
    words = ((coarse % (1 << 24)) << 8) | fine

    # The serial date counts days from 1899-12-30. The last three fields
    # are vacuum, atmospheric pressure and temperature.
    date = 45658.5 + elapsed / 86400
    header = struct.pack(
        "<4sdiidfff", b"GABL", date, count, divider, wavelength_um, 0.001, 750, 20
    )
    path.write_bytes(header + words.astype("<u4").tobytes())
    return time, distance


def test_ideal_binary_drop(tmp_path):
    path = tmp_path / "SingleDrop001"
    expected_time, expected_distance = write_drop(path)
    time, distance, meta = read_binary_drop(path, dist_ivals=True)

    assert meta["time"] == datetime(2025, 1, 1, 12)
    assert meta["npoints"] == len(time) == 5702
    assert meta["divider"] == 250
    assert meta["pres"] == 750
    assert meta["temp"] == 20
    np.testing.assert_allclose(time, expected_time, rtol=0, atol=TICK / 2)
    np.testing.assert_allclose(distance, expected_distance, rtol=0, atol=1e-15)

    # The first crossing is exactly on a clock edge. At later crossings the
    # positional error is bounded by the final speed times half a fine tick.
    final_speed = VELOCITY + GRAVITY * expected_time[-1]
    trajectory = VELOCITY * time + GRAVITY * time**2 / 2
    np.testing.assert_allclose(
        distance, trajectory, rtol=0, atol=final_speed * TICK / 2
    )

    fit = FreeFallDrop(time, distance, meta=meta).fit()
    # For this fixed trajectory, rounding the crossing times shifts the
    # least-squares gravity by about 0.008 µGal.
    assert abs(fit.results["g0"] - GRAVITY * 1e8) < 0.02


# Apparent acceleration offsets in µGal, keyed by one-based drop number.
OUTLIERS = {12: 2300, 41: -1400, 67: 480}


def write_series(root):
    """Generate one synthetic session with 80 drops spaced 10 seconds apart."""
    series = root / "Series001"
    series.mkdir(parents=True)
    (root / "seance.ini").write_text(
        """[SeanceParams]
SeanceName=North
LocateName=Synthetic
GravimeterHeight=0.9
CorrectK=0
X_Polus=0
Y_Polus=0
Latitude=48
Longitude=15
Altitude=250
ActualPressure=750
Temperature=20
""",
        encoding="ascii",
    )
    rng = np.random.default_rng(2025)
    # Treat platform acceleration (100 µGal RMS) as constant during each drop.
    offsets = rng.normal(0, 100, 80)
    for number, offset in OUTLIERS.items():
        offsets[number - 1] += offset
    for number, offset in enumerate(offsets, start=1):
        write_drop(
            series / f"SingleDrop{number:03}",
            gravity=GRAVITY + offset * 1e-8,
            elapsed=10 * (number - 1),
            rng=rng,
        )
    return offsets


def test_noisy_series(tmp_path):
    offsets = write_series(tmp_path)
    # Only the simulated motion affects the crossings. No environmental
    # or finite-light-speed corrections are needed to recover the input.
    project = GABLProject(load_from_path(tmp_path), corrections={})
    project.proc_drops()
    np.testing.assert_array_equal(project.data.nn, np.arange(1, 81))
    gravity = project.data.g_result.to_numpy()
    # The oscillation and jitter leave roughly 2 nm RMS after the quadratic
    # fit and perturb each fitted acceleration by less than 15 µGal.
    residuals = [drop.stats_results.resid for drop in project.get_drops()]
    assert 1.8e-9 < np.sqrt(np.mean(np.square(residuals))) < 2.5e-9
    np.testing.assert_allclose(gravity - GRAVITY * 1e8, offsets, rtol=0, atol=15)

    # The two largest disturbances initially mask the third.
    first_pass = np.abs(gravity - gravity.mean()) > 3 * gravity.std()
    assert set(project.data.nn[first_pass]) == {12, 41}
    project.filter().mean()
    assert set(project.data.nn[~project.data.accepted]) == set(OUTLIERS)
    assert len(project.get_drops()) == 77

    clean = ~np.isin(np.arange(1, 81), list(OUTLIERS))
    accepted = gravity[clean]
    assert len(project._set._data) == 1
    result = project._set._data.iloc[0]
    assert result.accepted == 77
    assert result.rejected == 3
    assert abs(result.g_result - accepted.mean()) < 1e-6
    assert abs(result.stdev - accepted.std(ddof=1)) < 1e-6
    assert abs(result.err - accepted.std(ddof=1) / np.sqrt(77)) < 1e-6
    assert abs(result.g_result - GRAVITY * 1e8 - offsets[clean].mean()) < 2
    assert abs(result.g_result - GRAVITY * 1e8) < 3 * result.err


@pytest.mark.parametrize(
    ("tide", "pole", "use_file"),
    [
        ("prolet", "legacy", True),
        ("prolet", "iers", True),
        ("pygtide", "legacy", True),
        ("pygtide", "iers", True),
        ("pygtide", "iers", False),
    ],
)
def test_cli_correction_sources(tmp_path, monkeypatch, capsys, tide, pole, use_file):
    write_series(tmp_path / "data")
    monkeypatch.chdir(tmp_path)
    # Keep the combined column distinct so using it in either term is visible.
    Path("tide.dat").write_text(
        "20250101 100000 400 100 20\n20250101 121500 400 100 20\n"
    )

    def legacy_lookup(jd):
        assert pole == "legacy"
        return np.full(len(jd), 0.1) * u.arcsec, np.full(len(jd), 0.2) * u.arcsec

    def capture_report(project):
        reports.append(project)
        report(project)

    reports = []
    report = GABLProject.report
    monkeypatch.setattr(GABLProject, "report", capture_report)
    monkeypatch.setattr(gabl, "get_polar_motion", legacy_lookup)

    args = ["data"]
    if use_file:
        args += ["--tide", "tide.dat"]
    if tide == "pygtide":
        args += ["--tide-model", "pygtide"]
    if pole == "iers":
        args += ["--polar-model", "iers"]
    if tide == "pygtide" or pole == "iers":
        args += ["--ellipsoidal-height", "280", "--timezone", "1.5"]
    if tide == "pygtide" and pole == "iers" and use_file:
        args += ["--tide-iers", "rapid", "--polar-iers", "predicted"]

    with pd.option_context("display.float_format", None):
        gabl.main(args)

    (project,) = reports
    rows = project.data
    assert Path.cwd() == tmp_path
    assert (tmp_path / "data" / "final.txt").is_file()
    assert len(rows) == 80
    assert rows.index[0] == datetime(2025, 1, 1, 12) - pd.Timedelta(
        hours=1.5 if "--timezone" in args else 0
    )
    np.testing.assert_array_equal(rows.height, 250)

    if tide == "prolet":
        np.testing.assert_array_equal(rows.c_tide, -10)
    else:
        assert project.corrections["c_tide"][0] is corrections.solid_earth_tide
        assert project.quantity("c_tide").info.meta["ellipsoidal_height_m"] == 280
        policy = "rapid" if "--tide-iers" in args else "final"
        assert project.corrections["c_tide"][1]["earth_orientation"] == policy
    if pole == "legacy":
        np.testing.assert_array_equal(rows.xp, 0.1)
        np.testing.assert_array_equal(rows.yp, 0.2)
    else:
        assert project.corrections["c_polar"][0] is corrections.polar_motion
        policy = "predicted" if "--polar-iers" in args else "final"
        assert project.corrections["c_polar"][1]["earth_orientation"] == policy
        assert (
            project.quantity("c_polar").info.meta["earth_orientation"]["status"]
            == "final"
        )

    assert ("Ocean loading omitted" in capsys.readouterr().err) == (not use_file)
    assert ("c_ocean" in rows) == use_file
    if use_file:
        np.testing.assert_array_equal(rows.c_ocean, -2)
    expected = (
        rows.g + rows.c_polar + rows.c_vac + rows.c_atm + rows.c_dop + rows.c_tide
    )
    if use_file:
        expected -= 2
    np.testing.assert_array_equal(rows.g_result, expected)
