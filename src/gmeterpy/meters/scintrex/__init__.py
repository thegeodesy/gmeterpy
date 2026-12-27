"""Scintrex readers, calibration and noise records."""

from gmeterpy import _resolve

_EXPORTS = {
    "CalibratedTraverse": "calibration",
    "NoiseRecord": "noise",
    "ScaleCalibration": "calibration",
    "ScintrexCG5": "cg",
    "ScintrexCG6": "cg",
    "ScintrexExport": "export",
    "apply_noise": "noise",
    "calibrate_traverse": "calibration",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    """Resolve a public name on first use."""
    value = _resolve(__name__, _EXPORTS, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
