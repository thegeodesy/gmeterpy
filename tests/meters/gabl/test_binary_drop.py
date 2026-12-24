"""Recover a constant-gravity trajectory from a synthetic GABL binary drop."""

import struct
from datetime import datetime

import numpy as np

from gmeterpy.meters.freefall.drop import FreeFallDrop
from gmeterpy.meters.gabl.parser import read_binary_drop

GRAVITY = 9.81  # m/s², positive downwards
VELOCITY = 0.45  # m/s at the first crossing
TICK = 1 / (150_000_000 * 256)  # seconds


def write_ideal_drop(path):
    """Write an ideal drop and return the unquantised trajectory in SI units."""
    count = 5702
    divider = 250
    wavelength_um = 0.532
    distance = np.arange(count) * (divider * wavelength_um * 1e-6 / 2)
    # Solve z = v₀ t + g t² / 2 without subtracting nearly equal speeds.
    time = 2 * distance / (VELOCITY + np.sqrt(VELOCITY**2 + 2 * GRAVITY * distance))

    # The fine byte measures how far the crossing precedes the next clock edge.
    ticks = np.rint(time / TICK).astype(np.int64)
    coarse = (ticks + 255) // 256
    fine = coarse * 256 - ticks
    assert np.ptp(fine) == 255  # Full range for the reader's fine normalisation.
    assert coarse[-1] // (1 << 24) == 2  # Two 24-bit counter rollovers.
    words = ((coarse % (1 << 24)) << 8) | fine

    # The serial date counts days from 1899-12-30. The last three fields
    # are vacuum, atmospheric pressure and temperature.
    header = struct.pack(
        "<4sdiidfff", b"GABL", 45658.5, count, divider, wavelength_um, 0.001, 750, 20
    )
    path.write_bytes(header + words.astype("<u4").tobytes())
    return time, distance


def test_ideal_binary_drop(tmp_path):
    path = tmp_path / "SingleDrop001"
    expected_time, expected_distance = write_ideal_drop(path)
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
