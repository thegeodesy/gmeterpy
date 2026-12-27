"""Gravity observations, relative measurements and networks."""

from gmeterpy import _resolve

_EXPORTS = {
    "GravityValues": "values",
    "Network": "network",
    "Readings": "readings",
    "RelativeReadings": "relative",
    "Ties": "relative",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    """Resolve a public name on first use."""
    value = _resolve(__name__, _EXPORTS, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
