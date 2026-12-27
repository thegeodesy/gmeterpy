"""Physical models for gravity observations."""

from gmeterpy import _resolve

_EXPORTS = {
    "Measurement": "measurement",
    "VerticalGravityProfile": "vgrad",
    "atmospheric_pressure_correction": "atmosphere",
    "get_polar_motion": "polar_motion",
    "get_polar_motion_auto": "polar_motion",
    "normal_pressure": "atmosphere",
    "ocean_loading": "ocean_loading",
    "polar_motion_correction": "polar_motion",
    "polynomial_vgg_correction": "vgrad",
    "polynomial_vgg_correction_uncertainty": "vgrad",
    "solid_earth_tide": "tides",
    "tides": "tides",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    """Resolve a public name on first use."""
    value = _resolve(__name__, _EXPORTS, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
