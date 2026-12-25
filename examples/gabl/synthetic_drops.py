"""Create a small synthetic GABL occupation for the ocean loading example."""

import struct
from datetime import datetime, timedelta

import numpy as np


def _write_drop(path, epoch, gravity):
    """Encode one ballistic trajectory as GABL optical fringe crossings."""
    divider = 250
    wavelength_um = 0.532
    distance = np.arange(5702) * divider * wavelength_um * 1e-6 / 2
    velocity = 0.45  # m/s at the first crossing
    seconds = 2 * distance / (velocity + np.sqrt(velocity**2 + 2 * gravity * distance))

    # The high 24 bits count 150 MHz clock edges. The low byte measures
    # how far the crossing preceded the next edge, in 1/256 of a cycle.
    ticks = np.rint(seconds * 150e6 * 256).astype(np.int64)
    edge = (ticks + 255) // 256
    words = ((edge & 0xFFFFFF) << 8) | (edge * 256 - ticks)

    days = (epoch - datetime(1899, 12, 30)) / timedelta(days=1)
    header = struct.pack(
        "<4sdiidfff", b"GABL", days, len(words), divider, wavelength_um, 0.001, 750, 20
    )
    path.write_bytes(header + words.astype("<u4").tobytes())


def write_occupation(directory):
    """Write two opposing sessions with two series of 20 synthetic drops each.

    Parameters
    ----------
    directory : pathlib.Path
        Root for the new North and South session directories. The
        instrument clock is UTC. Latitude and east longitude are in
        degrees, and the recorded elevation is 250 m.

    Returns
    -------
    None
        Writes session headers and numbered binary files. The nominal
        downward acceleration is 9.81 m/s² with simulated drop scatter.
        One disturbed trajectory illustrates rejection. No environmental
        model is fitted to or injected into the trajectories.

    Raises
    ------
    OSError
        If a session already exists or its files cannot be written.
    """
    rng = np.random.default_rng(2025)
    for direction, hour in (("North", 12), ("South", 16)):
        session = directory / direction
        session.mkdir(parents=True)
        (session / "seance.ini").write_text(
            f"""[SeanceParams]
SeanceName={direction}
LocateName=DEMO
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

        for number in (1, 2):
            series = session / f"Series{number:03}"
            series.mkdir()
            start = datetime(2025, 1, 1, hour, 10 * (number - 1))

            offsets = rng.normal(0, 50, 20)  # µGal
            if direction == "North" and number == 1:
                offsets[6] += 1500

            for index, offset in enumerate(offsets):
                epoch = start + timedelta(seconds=10 * index)
                path = series / f"SingleDrop{index + 1:03}"
                _write_drop(path, epoch, 9.81 + offset * 1e-8)
