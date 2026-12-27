"""Instrument readers and processing for absolute and relative gravimeters."""

from gmeterpy import _resolve

_EXPORTS = {
    "GABLProject": "gabl",
    "ScintrexCG5": "scintrex",
    "ScintrexCG6": "scintrex",
    "gPhone": "gphone",
}
__all__ = sorted(_EXPORTS)

_MODULES = {name: name for name in ("freefall", "gabl", "gphone", "scintrex")}


def __getattr__(name):
    """Resolve a public name on first use."""
    value = _resolve(__name__, _EXPORTS | _MODULES, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__) | set(_MODULES))
