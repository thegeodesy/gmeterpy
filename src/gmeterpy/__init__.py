"""Gravity observations, instruments, physical models and analysis."""

from importlib import import_module as _import_module
from importlib.metadata import version as _version

__version__ = _version("gmeterpy")

__all__ = [
    "__version__",
    "analysis",
    "cli",
    "constants",
    "core",
    "data",
    "io",
    "meters",
    "models",
    "plotting",
    "units",
]


def __getattr__(name):
    """Load a public submodule on first access, including through a package alias."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    return _import_module(f".{name}", __name__)


def __dir__():
    return sorted(set(globals()) | set(__all__))
