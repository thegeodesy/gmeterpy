"""Stable JSON unit tokens for gravity archives and replay identities.

A named unit has one token. The empty token denotes an unscaled ratio.
Products store a positive scale and sorted (token, exponent) pairs.
Values and signed uncertainty responses stay in their original units.
"""

import math

import gmeterpy.units as u

# These strings are file-format identifiers. Keep them independent of
# display precision, aliases, enabled unit registries and locale.
_UNITS = {
    "": u.one,
    "Gal": u.Gal,
    "mGal": u.mGal,
    "uGal": u.uGal,
    "nGal": u.nGal,
    "E": u.E,
    "mE": u.mE,
    "uE": u.uE,
    "km": u.km,
    "m": u.m,
    "cm": u.cm,
    "mm": u.mm,
    "um": u.um,
    "nm": u.nm,
    "s": u.s,
    "ms": u.ms,
    "us": u.us,
    "ns": u.ns,
    "min": u.min,
    "h": u.h,
    "d": u.d,
    "Hz": u.Hz,
    "rad": u.rad,
    "deg": u.deg,
    "arcmin": u.arcmin,
    "arcsec": u.arcsec,
    "mas": u.mas,
    "Pa": u.Pa,
    "hPa": u.hPa,
    "kPa": u.kPa,
    "mmHg": u.cds.mmHg,
    "deg_C": u.deg_C,
    "K": u.K,
    "percent": u.percent,
    "kg": u.kg,
    "A": u.A,
    "mol": u.mol,
    "cd": u.cd,
    # Detector signals and sampling coordinates in auxiliary input columns.
    "ct": u.ct,
    "adu": u.adu,
    "pix": u.pix,
    "ph": u.photon,
    "electron": u.electron,
    "DN": u.DN,
    "chan": u.chan,
    "bin": u.bin,
    "bit": u.bit,
    "beam": u.beam,
    "vox": u.vox,
}
_CODES = {unit: code for code, unit in _UNITS.items()}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def unit_record(unit):
    """Encode a unit without formatting it or converting its numerical data."""
    if unit in _CODES:
        return _CODES[unit]

    # An unlisted prefix or derived unit can still be represented exactly
    # by an explicit scale in the supported physical bases.
    expanded = unit if all(base in _CODES for base in unit.bases) else unit.decompose()
    if any(base not in _CODES for base in expanded.bases):
        raise ValueError(f"Unsupported physical unit {unit!r}")
    scale = float(expanded.scale)
    powers = sorted(
        [_CODES[base], int(power) if int(power) == power else float(power)]
        for base, power in zip(expanded.bases, expanded.powers, strict=True)
    )
    record = {"scale": scale, "powers": powers}
    if read_unit(record) != unit:
        raise ValueError(f"Cannot preserve physical unit {unit!r}")
    return record


def read_unit(record):
    """Read a token or explicit product using only the archive vocabulary."""
    if isinstance(record, str) and record in _UNITS:
        return _UNITS[record]
    if not isinstance(record, dict) or set(record) != {"scale", "powers"}:
        raise ValueError("Unknown physical unit record")

    scale, powers = record["scale"], record["powers"]
    if not _number(scale) or scale <= 0 or not isinstance(powers, list):
        raise ValueError("Invalid unit scale or powers")
    bases, exponents = [], []
    previous = ""
    for term in powers:
        if not isinstance(term, list) or len(term) != 2:
            raise ValueError("Invalid unit factor")
        code, power = term
        if (
            not isinstance(code, str)
            or code not in _UNITS
            or code <= previous
            or not _number(power)
            or power == 0
        ):
            raise ValueError("Invalid or repeated unit factor")
        previous = code
        bases.append(_UNITS[code])
        exponents.append(power)
    return u.CompositeUnit(scale, bases, exponents)
