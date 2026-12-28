"""Enforce the gMeterPy dependency boundary in isolated CI environments."""

from importlib.metadata import distributions


def check_dependencies(names):
    """Reject the astronomy and harmonic toolkits while allowing IERS data."""
    forbidden = {"astropy", "pyshtools"}.intersection(name.lower() for name in names)
    if forbidden:
        raise ValueError(f"Unexpected gravity dependencies: {sorted(forbidden)}")


if __name__ == "__main__":
    check_dependencies(dist.name for dist in distributions())
