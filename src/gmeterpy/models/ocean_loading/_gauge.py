"""Principal water-level harmonics for local coastal loading."""

import csv
import re
from cmath import rect
from hashlib import sha256
from io import BytesIO, TextIOWrapper
from itertools import batched
from math import isfinite, radians
from pathlib import Path

import numpy as np
from thegeodesy.analysis.constituents import fit_constituents
from thegeodesy.referencing import Epoch

from .._iers import installed_orientation
from ._harmonics import MAJOR
from ._prediction import _fes_arguments

# Fit neighbouring lines, long periods and shallow-water terms along with
# the eight principal waves. Only the latter supply observed local heights.
_FIT = (
    "MM",
    "MF",
    "MSF",
    "MTM",
    "Q1",
    "O1",
    "M1",
    "P1",
    "S1",
    "K1",
    "J1",
    "OO1",
    "2N2",
    "MU2",
    "N2",
    "NU2",
    "M2",
    "L2",
    "T2",
    "S2",
    "K2",
    "MN4",
    "M4",
    "MS4",
    "S4",
    "M6",
    "2MS6",
    "2SM6",
    "M8",
    "SA",
    "SSA",
)


def _constants(rows):
    """Convert supplied amplitudes and Greenwich lags to complex metres."""
    heights = {}
    for row in rows:
        if len(row) != 3:
            raise ValueError("Expected three fields per gauge harmonic")
        name = row[0].strip().upper()
        if name not in MAJOR or name in heights:
            raise ValueError(f"Unsupported or duplicate gauge constituent {name!r}")

        amplitude, lag = map(float, row[1:])
        if not isfinite(amplitude) or amplitude < 0 or not 0 <= lag <= 360:
            raise ValueError(f"Invalid gauge amplitude or Greenwich lag for {name}")
        heights[name] = rect(amplitude, -radians(lag))

    if not heights:
        raise ValueError("Expected at least one gauge harmonic")
    return heights


def _solve(reduced):
    """Recover complex coefficients from the streamed augmented QR factor.

    Left orthogonal reduction preserves the least-squares objective and
    singular values. Restore the complex columns from [Re(z), -Im(z)].
    Only use coefficients and rank here. The reduced row count cannot
    supply the residual degrees of freedom of the original record.
    """
    real, negative_imag = np.split(reduced[:, 2:-1], 2, axis=1)
    fit = fit_constituents(
        reduced[:, -1],
        real - 1j * negative_imag,
        nuisance=reduced[:, :2],
        rtol=1e-3,
    )
    if fit.rank < reduced.shape[1] - 1:
        raise ValueError("Gauge sampling cannot separate the fitted constituents")
    return fit.coefficients


def _fit_levels(rows, *, block_size=8192):
    """Fit a mean, linear trend and 31 tide constituents to UTC observations.

    Reduce the augmented least-squares system by QR in blocks. This keeps
    the design matrix bounded even for multi-year minute records and
    preserves the singular values used to detect poor sampling.
    """
    table = None
    reduced = np.empty((0, 3 + 2 * len(_FIT)))
    start = last = None
    count = 0

    for block in batched(rows, block_size):
        if any(
            len(row) != 2 or "T" not in row[0] or not row[0].endswith("Z")
            for row in block
        ):
            raise ValueError(
                "Expected UTC gauge times ending in Z and levels in metres"
            )

        times, values = zip(*block, strict=True)
        # A gauge reporting whole minutes can omit the seconds field.
        labels = [
            t[:-1] + ":00Z" if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}Z", t) else t
            for t in times
        ]
        try:
            epochs = Epoch.from_iso(labels, scale="utc", precision=3)
        except ValueError as exc:
            raise ValueError(f"Invalid UTC gauge timestamp: {exc}") from exc

        levels = np.asarray(values, dtype=float)
        if not np.isfinite(levels).all():
            raise ValueError("Expected finite gauge water levels")
        if (last is not None and epochs[0] <= last) or np.any(
            epochs[1:] <= epochs[:-1]
        ):
            raise ValueError("Gauge times must be strictly increasing")

        if start is None:
            table = installed_orientation(epochs, "final", component="ut1")
            start = epochs[0]
        last = epochs[-1]
        count += len(block)

        rotation = table.rotation(epochs)
        phase, factor, greenwich = _fes_arguments(
            rotation.mjd, rotation.tt_minus_ut1 / 86400, _FIT
        )
        waves = factor * np.exp(1j * (np.deg2rad(greenwich) + phase))
        trend = (epochs.mjd - start.mjd) / 365.25
        system = np.column_stack(
            (np.ones(len(block)), trend, waves.real, -waves.imag, levels)
        )
        reduced = np.linalg.qr(np.vstack((reduced, system)), mode="r")

    # The annual spacing between S1 and K1 sets the minimum record length.
    if start is None or last.mjd - start.mjd < 365:
        raise ValueError("Gauge observations must span at least 365 days")

    coefficients = dict(zip(_FIT, _solve(reduced), strict=True))
    description = (
        f"31-wave gauge fit with final IERS B and FES nodal factors, "
        f"{count} levels from {start.isoformat()} to {last.isoformat()} UTC"
    )
    return (
        {name: coefficients[name] for name in MAJOR},
        description,
        table.final.source_sha256,
    )


def gauge_heights(source):
    """Read one gauge CSV and identify the exact inputs to its harmonics."""
    raw = Path(source).read_bytes()
    sources = (("tide_gauge.csv", sha256(raw).hexdigest()),)
    with TextIOWrapper(BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        try:
            header = next(rows, None)
            if header == ["constituent", "amplitude_m", "greenwich_lag_deg"]:
                return _constants(rows), "gauge harmonics", sources
            if header == ["time_utc", "water_level_m"]:
                heights, method, digest = _fit_levels(rows)
                return heights, method, (*sources, ("iers_b", digest))
        except csv.Error as exc:
            raise ValueError(f"Invalid tide gauge CSV: {exc}") from exc

    raise ValueError(
        "Expected gauge CSV header time_utc,water_level_m or "
        "constituent,amplitude_m,greenwich_lag_deg"
    )
