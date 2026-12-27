"""Wire spellings used by GABL 1–3 and relative network 1.

A slash surrounded by spaces divides products. A slash in a fractional
power belongs to the exponent. These conventions apply only to old files.
"""

import math
import re
from fractions import Fraction

_FACTOR = re.compile(r"([a-zA-Z_%]+)(?:(\d+)|\((\d+)/(\d+)\))?")
_SCALE = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")

# Earlier records used the short display names. In particular ct and ph
# denote detector counts and photons, regardless of any installed aliases.
_NAMES = {"%": "percent", "mbar": "hPa", "Eotvos": "E", "photon": "ph"}
_SCALED = {
    "GHz": (1e9, "Hz"),
    "MHz": (1e6, "Hz"),
    "kHz": (1e3, "Hz"),
    "mHz": (1e-3, "Hz"),
    "bar": (1e5, "Pa"),
    "g": (0.001, "kg"),
}


def legacy_record(text):
    """Translate a historical GABL expression to a validated record candidate."""
    if not isinstance(text, str):
        raise ValueError("Invalid historical unit")
    if not text:
        return ""
    numerator, slash, denominator = text.partition(" / ")
    if not numerator or (slash and not denominator):
        raise ValueError("Incomplete historical unit")
    if denominator.startswith("(") and denominator.endswith(")"):
        denominator = denominator[1:-1]
        if not denominator:
            raise ValueError("Empty unit denominator")

    terms = numerator.split(" ")
    scale = float(terms.pop(0)) if _SCALE.fullmatch(terms[0]) else 1.0
    powers = {}
    for sign, factors in ((1, terms), (-1, denominator.split(" ") if slash else ())):
        for term in factors:
            matched = _FACTOR.fullmatch(term)
            if not matched:
                raise ValueError("Invalid historical unit factor")
            token, integer, top, bottom = matched.groups()
            if bottom and int(bottom) == 0:
                raise ValueError("Invalid unit exponent")
            power = sign * (int(top) / int(bottom) if top else int(integer or 1))
            token = _NAMES.get(token, token)
            if token in _SCALED:
                multiplier, token = _SCALED[token]
                scale *= multiplier**power
            if token in powers or not power:
                raise ValueError("Repeated or zero unit factor")
            powers[token] = power

    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid historical unit scale")
    if scale == 1 and len(powers) == 1 and next(iter(powers.values())) == 1:
        return next(iter(powers))
    return {"scale": scale, "powers": [[k, powers[k]] for k in sorted(powers)]}


def network_unit_text(record):
    """Render the exact unit spelling used in the v1 network digest."""
    if isinstance(record, str):
        return "%" if record == "percent" else record

    scale = record["scale"]
    top = [] if scale == 1 else [format(scale, "g")]
    bottom = []
    for name, power in sorted(record["powers"], key=lambda pair: (-pair[1], pair[0])):
        if name == "percent":
            name = "%"
        exponent = abs(power)
        if exponent != 1:
            if int(exponent) == exponent:
                name += str(int(exponent))
            else:
                name += f"({Fraction(exponent).limit_denominator()})"
        (top if power > 0 else bottom).append(name)
    numerator = " ".join(top)
    if not bottom:
        return numerator
    denominator = " ".join(bottom)
    if len(bottom) > 1:
        denominator = f"({denominator})"
    return f"{numerator or '1'} / {denominator}"
