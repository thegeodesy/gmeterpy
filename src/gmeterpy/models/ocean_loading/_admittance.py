"""Interpolate station gravity admittances over the degree-two HW95 spectrum."""

from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
from io import BytesIO

import erfa
import numpy as np
from thegeodesy import u
from thegeodesy.celestial import tidal_arguments
from thegeodesy.earth import expand_admittance, synthesise_constituents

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
    start, end = np.rad2deg(tidal_arguments(days, days))
    frequencies = codes @ ((end - start) / 0.5)
    return codes, heights[keep], frequencies, sha256(raw).hexdigest()


def _line_names(codes):
    """Identify each HW95 line by its six signed multipliers."""
    return tuple(",".join(map(str, code)) for code in codes)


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
    # HW95 has signed potential heights. Inferred waves carry offsets
    # of 90, 0 and 180 degrees in the three respective bands. Supplied
    # anchors retain their individual Greenwich offsets instead.
    rules = {1: ("cubic", 1), 2: ("cubic", 0)}
    if mode == "full":
        rules[0] = ("linear", 2)
    coefficients = expand_admittance(
        values * u.uGal,
        lines=_line_names(codes),
        frequencies=frequencies,
        heights=heights * u.m,
        bands=codes[:, 0],
        anchors=_line_names(arguments[:6].T.astype(int)),
        offsets=arguments[6].astype(int),
        rules=rules,
    )
    return codes, coefficients.magnitude, digest


def predict(ut1, tt, harmonics, mode):
    """Sum the expanded bands in µGal, with nodal satellites already present."""
    codes, coefficients, digest = _expand(harmonics, mode)
    lines = _line_names(codes)
    values = np.empty(len(ut1), dtype=float)

    # Bound the epoch-by-line matrix. Bare arguments already include
    # the negative lunar node. Apply the correction sign exactly once.
    for start in range(0, len(ut1), 2048):
        rows = slice(start, start + 2048)
        angles = tidal_arguments(ut1[rows], tt[rows])
        downward = synthesise_constituents(
            coefficients * u.uGal,
            np.exp(1j * (angles @ codes.T)),
            waves=lines,
            phasor_waves=lines,
        )
        values[rows] = -downward.magnitude

    return values, len(codes), digest
