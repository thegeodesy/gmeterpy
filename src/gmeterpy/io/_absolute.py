"""Independent absolute visits using the existing data-only GABL archive."""

from dataclasses import fields

from gmeterpy.analysis import AbsoluteOccupation
from gmeterpy.meters.gabl import _archive
from gmeterpy.meters.gabl._resume import restore_revision, revision_state
from gmeterpy.uncertainty import Quantity

_DECLARATIONS = ("point", "instrument", "tide_system", "correction_basis")
_REPORT_FIELDS = tuple(f.name for f in fields(AbsoluteOccupation) if f.init)


def save_occupation(visit, path, overwrite):
    """Store a report as supplied or retain the full fitted history once."""
    if visit.revision is None:
        state = {"report": {key: getattr(visit, key) for key in _REPORT_FIELDS}}
    else:
        state = {
            "declarations": {key: getattr(visit, key) for key in _DECLARATIONS},
            "revision": revision_state(visit.revision),
        }
    _archive.save(path, "absolute", state, overwrite=overwrite)


def load_occupation(path, sources):
    """Read inside the caller's transaction, never executing a predictor."""
    try:
        state = _archive.load(path, "absolute", sources=sources)
        if set(state) == {"report"}:
            report = state["report"]
            if set(report) != set(_REPORT_FIELDS) or not isinstance(
                report["gravity"], Quantity
            ):
                raise ValueError("Incomplete absolute gravity report")
            return AbsoluteOccupation(**report)
        if set(state) != {"declarations", "revision"} or set(
            state["declarations"]
        ) != set(_DECLARATIONS):
            raise ValueError("Invalid absolute occupation declarations")
        revision = restore_revision(state["revision"])
        return AbsoluteOccupation.from_gabl(revision, **state["declarations"])
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Invalid absolute occupation archive") from exc
