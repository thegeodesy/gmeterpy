"""Interpolate station gravity admittances over the degree-two HW95 spectrum."""

from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
from io import BytesIO

import erfa
import numpy as np

from ._harmonics import MAJOR

ADMITTANCE_MODES = ("auto", "off", "short", "full")
_TABLE = "hw1995_tab.txt"


def resolve_admittance(constituents, mode):
    """Choose supported bands for auto and enforce explicit modes strictly."""
    if not isinstance(mode, str) or mode not in ADMITTANCE_MODES:
        raise ValueError("Expected admittance 'auto', 'off', 'short' or 'full'")
    if mode == "off":
        return mode

    missing = [name for name in MAJOR if name not in constituents]
    has_long_period = any(name in constituents for name in ("MM", "MF", "SSA"))
    if mode == "auto":
        if missing:
            return "off"
        return "full" if has_long_period else "short"

    if missing:
        raise ValueError(f"Missing waves for tidal admittance: {', '.join(missing)}")
    if mode == "full" and not has_long_period:
        raise ValueError(
            "Full admittance requires at least one of MM, MF or SSA. "
            "Use short admittance for the eight principal waves."
        )
    return mode


def _angles(ut1, tt):
    """Greenwich arguments in degrees, with the negative lunar node of HW95."""
    from pyTMD.astro import mean_longitudes

    s, h, p, node, peri = mean_longitudes(tt, method="ASTRO5")
    tau = 360 * (ut1 % 1) - s + h
    return np.column_stack((tau, s, h, p, -node, peri))


@lru_cache(maxsize=1)
def _catalogue(raw):
    """Combine HW95 potential heights in metres before selecting the lines."""
    table = np.loadtxt(BytesIO(raw), skiprows=1, usecols=range(13))
    # Degree, eleven astronomical multipliers and signed potential height.
    # Several bodies drive the same argument, including K1, K2 and Ssa.
    terms = table[(table[:, 0] == 2) & table[:, 1:12].any(axis=1)]
    codes, group = np.unique(terms[:, 1:12].astype(int), axis=0, return_inverse=True)
    heights = np.bincount(group.ravel(), weights=terms[:, 12])

    keep = np.abs(heights) >= 0.00005
    if codes[keep, 6:].any() or np.bincount(codes[keep, 0]).tolist() != [79, 154, 109]:
        raise RuntimeError("Unexpected HW95 degree-two spectrum")
    codes = codes[keep, :6]

    # Fixed interpolation frequencies make each prediction independent of
    # the order and date range of the query. No angle wraps in this half day
    # centred on J2000. The phases themselves use the observation epochs.
    days = erfa.DJM00 + np.array([-0.25, 0.25])
    start, end = _angles(days, days)
    frequencies = codes @ ((end - start) / 0.5)
    return codes, heights[keep], frequencies, sha256(raw).hexdigest()


def _interpolate(x, y, frequencies):
    """Interpolate complex admittance within a band, holding both ends flat."""
    from scipy.interpolate import CubicSpline

    if x.size <= 3:
        return np.interp(frequencies, x, y)

    # Each endpoint slope is the derivative of the parabola through
    # its nearest three (unequally spaced) admittances.
    slopes = np.gradient(y, x, edge_order=2)
    spline = CubicSpline(x, y, bc_type=((1, slopes[0]), (1, slopes[-1])))
    return spline(np.clip(frequencies, x[0], x[-1]))


def _expand(harmonics, mode):
    """Return line arguments and downward coefficients with phase offsets."""
    from pyTMD.constituents import coefficients_table

    raw = files("pyTMD").joinpath("data", _TABLE).read_bytes()
    codes, heights, frequencies, digest = _catalogue(raw)
    if mode == "short":
        short = codes[:, 0] != 0
        codes, heights, frequencies = codes[short], heights[short], frequencies[short]

    names = harmonics.constituents
    waves = [name for name in names if mode == "full" or name in MAJOR]
    given = dict(zip(names, harmonics.coefficients_uGal, strict=True))
    values = np.array([given[name] for name in waves], dtype=complex)
    arguments = coefficients_table([name.lower() for name in waves], corrections="FES")
    index = {tuple(code): i for i, code in enumerate(codes)}
    knots = np.array([index[tuple(code)] for code in arguments[:6].T])

    species = codes[:, 0]
    admittance = values / np.abs(heights[knots])
    response = np.empty(len(codes), dtype=complex)
    for band in np.unique(species):
        selected = species == band
        anchors = species[knots] == band
        x = frequencies[knots[anchors]]
        order = np.argsort(x)
        response[selected] = _interpolate(
            x[order], admittance[anchors][order], frequencies[selected]
        )

    # Convert signed Cartwright-Tayler heights to the Greenwich phase
    # convention. Agnew (2008) explains the long-period sign reversal.
    phase = np.array([-1, 1j, 1])[species]
    coefficients = response * heights * phase
    coefficients[knots] = values * (1j ** arguments[6])
    return codes, coefficients, digest


def predict(ut1, tt, harmonics, mode):
    """Sum the expanded bands in µGal, with nodal satellites already present."""
    codes, coefficients, digest = _expand(harmonics, mode)
    values = np.empty_like(ut1)

    # Bound the epoch-by-line matrix for long records. The additive
    # correction is minus the real part of the complex gravity effect.
    for start in range(0, len(ut1), 2048):
        rows = slice(start, start + 2048)
        phase = np.deg2rad(_angles(ut1[rows], tt[rows]) @ codes.T)
        values[rows] = (
            np.sin(phase) @ coefficients.imag - np.cos(phase) @ coefficients.real
        )

    return values, len(codes), digest
