"""Observation collections and field decisions."""

from gmeterpy import _resolve

_EXPORTS = {
    "GravityValues": "values",
    "InstrumentConfiguration": "instruments",
    "InstrumentHistory": "instruments",
    "LocalOffset": "marks",
    "ReadingLocation": "marks",
    "Readings": "readings",
    "RelativeObservations": "relative",
    "RelativeReadings": "tables",
    "RelativeSurvey": "traverses",
    "RelativeTraverse": "traverses",
    "StationAssignment": "stations",
    "SurveyLocation": "marks",
    "SurveyMark": "marks",
    "Ties": "values",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    """Load the requested survey type without importing other collections."""
    value = _resolve(__name__, _EXPORTS, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
