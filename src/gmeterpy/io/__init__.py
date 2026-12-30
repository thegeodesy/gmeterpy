"""Shared gravity data formats, prediction tables and model resources."""

from gmeterpy import _resolve

_EXPORTS = {
    "BLQStation": "blq",
    "BLQTable": "blq",
    "gravity_corrections": "gravity",
    "reporting_sites": "gravity",
    "network_record": "gravity",
    "occupation_record": "gravity",
    "read_blq": "blq",
    "read_prolet": "prolet",
    "read_tsf": "tsoft",
    "read_vertical_ties": "vertical",
    "read_vertical_covariance": "vertical",
    "replay_marks": "gravity",
    "resources": "resources",
    "write_blq": "blq",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    """Load only the requested decoder or model catalogue."""
    value = _resolve(__name__, _EXPORTS, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
