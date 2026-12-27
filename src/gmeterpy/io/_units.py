"""Stable JSON unit tokens for gravity archives and replay identities.

A named unit has one token. The empty token denotes an unscaled ratio.
Products store a positive scale and sorted (token, exponent) pairs.
Values and signed uncertainty responses stay in their original units.
"""

import math
import struct

from thegeodesy import u


def _detector(name):
    """Keep detector signals distinct without redefining Pint aliases."""
    symbol = f"gmeterpy_{name}"
    if symbol not in u:
        u.define(f"{symbol} = [{symbol}]")
    return u.Unit(symbol)


# These strings are file-format identifiers. Keep them independent of
# display precision, aliases, enabled unit registries and locale.
_UNITS = {
    "": u.dimensionless,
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
    "mmHg": u.mmHg,
    "deg_C": u.degC,
    "K": u.K,
    "percent": u.percent,
    "kg": u.kg,
    "A": u.A,
    "mol": u.mol,
    "cd": u.cd,
    # The old ct and ph tokens mean counts and photons. In Pint those
    # abbreviations denote carats and picohours.
    "ct": u.count,
    "adu": _detector("adu"),
    "pix": u.pixel,
    "ph": _detector("photon"),
    "electron": _detector("electron"),
    "DN": _detector("DN"),
    "chan": _detector("channel"),
    "bin": _detector("bin"),
    "bit": u.bit,
    "beam": _detector("beam"),
    "vox": _detector("voxel"),
}
_CODES = {unit: code for code, unit in _UNITS.items()}
_SCALES = {}


def _scale_unit(scale):
    """Retain a file's numerical scale even in products and reciprocals."""
    # Pint stores factors in unit definitions, not Unit constructors. Bind
    # the exact binary64 scale to one dimensionless unit for this registry.
    name = "gmeterpy_scale_" + struct.pack(">d", scale).hex()
    if name not in _SCALES:
        if name not in u:
            u.define(f"{name} = {scale!r}")
        _SCALES[name] = scale
    return u.Unit(name)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _product(unit, scale):
    powers = []
    for name, power in u.Quantity(1, unit).to_tuple()[1]:
        if name in _SCALES:
            scale *= _SCALES[name] ** power
            continue
        token = _CODES.get(u.Unit(name))
        if token is None:
            return None
        powers.append([token, int(power) if int(power) == power else float(power)])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid unit scale")
    return {"scale": float(scale), "powers": sorted(powers)}


def unit_record(unit):
    """Encode a unit without formatting it or converting its numerical data."""
    if not isinstance(unit, u.Unit):
        raise TypeError("Expected a unit from the shared registry")
    if unit in _CODES:
        return _CODES[unit]

    record = _product(unit, 1.0)
    if record is not None:
        return record

    # Unlisted linear prefixes and derived units can still be represented
    # in the supported base units. An offset would change saved values.
    if u.Quantity(0, unit).to_base_units().magnitude != 0:
        raise ValueError(f"Unsupported physical unit {unit!r}")
    scale, base = u.get_base_units(unit)
    record = _product(base, scale)
    if record is None:
        raise ValueError(f"Unsupported physical unit {unit!r}")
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
    unit = u.dimensionless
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
        unit *= _UNITS[code] ** power
    if scale != 1:
        unit *= _scale_unit(float(scale))
    return unit
