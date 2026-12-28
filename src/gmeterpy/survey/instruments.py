"""Physical instruments, dated log entries and certificate applicability."""

from dataclasses import dataclass, fields
from datetime import datetime
from re import fullmatch

import pandas as pd

from .relative import _label


def _epoch(value):
    if isinstance(value, str):
        if not fullmatch(
            r"\d{4}-\d\d-\d\d(?:[ T]\d\d:\d\d(?::\d\d(?:\.\d{1,9})?)?"
            r"(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)?)?",
            value,
        ):
            raise ValueError(
                "Expected an ISO calendar epoch with at most nine fractional digits"
            )
    elif not isinstance(value, datetime):
        raise TypeError("Supply an ISO timestamp or datetime")
    epoch = pd.Timestamp(value)
    if pd.isna(epoch):
        raise ValueError("Missing occupation epoch or instrument boundary")
    return epoch.tz_localize("UTC") if epoch.tz is None else epoch.tz_convert("UTC")


@dataclass(frozen=True, slots=True, kw_only=True)
class InstrumentConfiguration:
    """One documented interval in the log of a physical gravimeter.

    Parameters
    ----------
    name : str
        Operating configuration of the complete instrument.
    valid_from, valid_until : str or datetime
        Inclusive start and exclusive end. ISO dates or naive times
        denote UTC. Supply up to nine fractional digits.
    event : str
        Reason the interval began. Use 'deployment', 'rename', 'repair',
        'reset', 'relocation' or 'recalibration'.
    label, location : str
        Display name and deployment location recorded at the time.
        Location identifies the deployment, independent of station stops.
    continuity : str
        Uninterrupted instrument state. A repair or reset requires a new
        state. Reuse after a relocation only with evidence in the log.
    reference : str
        Log entry documenting the change and continuity decision.
    calibrations : iterable of five-tuples, optional
        Approved (parameter, component ID, component configuration,
        certificate ID, version) entries. Use 'scale', the serial and
        the operating configuration for Scintrex. For GABL use
        the parameter and physical component from each certificate.
        Empty by default. A list of approvals confers no covariance
        and does not extend any certificate's validity.
    """

    name: str
    valid_from: str | datetime
    valid_until: str | datetime
    event: str
    label: str
    location: str
    continuity: str
    reference: str
    calibrations: tuple[tuple[str, str, str, str, str], ...] = ()

    def __post_init__(self):
        for name in ("name", "event", "label", "location", "continuity", "reference"):
            object.__setattr__(self, name, _label(getattr(self, name), name))
        if self.event not in {
            "deployment",
            "rename",
            "repair",
            "reset",
            "relocation",
            "recalibration",
        }:
            raise ValueError("Unknown instrument event")
        start, end = _epoch(self.valid_from), _epoch(self.valid_until)
        if start >= end:
            raise ValueError("Expected an increasing configuration interval")
        object.__setattr__(self, "valid_from", start)
        object.__setattr__(self, "valid_until", end)

        approved = []
        for link in self.calibrations:
            if not isinstance(link, (tuple, list)) or len(link) != 5:
                raise ValueError("Expected a five-part calibration reference")
            approved.append(tuple(_label(v, "calibration identity") for v in link))
        if len(set(approved)) != len(approved):
            raise ValueError("Duplicate calibration approval")
        object.__setattr__(self, "calibrations", tuple(approved))

    def _require(self, parameter, component, record):
        key = (
            parameter,
            component,
            record.configuration,
            record.certificate_id,
            record.version,
        )
        if key not in self.calibrations or (
            parameter == "scale" and record.configuration != self.name
        ):
            raise ValueError(
                "Calibration not approved for this instrument configuration"
            )

    def _record(self):
        return dict(
            name=self.name,
            valid_from=self.valid_from.isoformat(),
            valid_until=self.valid_until.isoformat(),
            event=self.event,
            label=self.label,
            location=self.location,
            continuity=self.continuity,
            reference=self.reference,
            calibrations=self.calibrations,
        )


@dataclass(frozen=True, slots=True)
class InstrumentHistory:
    """Track a physical gravimeter independently of labels and deployments.

    Parameters
    ----------
    id : str
        Stable physical identifier. Use this value as the instrument of
        an absolute occupation, even when the display label changes.
    model, serial : str
        Recorded model and serial, preserving leading zeroes. Scintrex
        uses the exact pair from the native traverse.
    configurations : iterable of InstrumentConfiguration
        Non-overlapping intervals. Gaps are allowed but cannot be used
        for observations. Entries are stored in chronological order.

    Examples
    --------
    >>> from gmeterpy.survey import InstrumentConfiguration, InstrumentHistory
    >>> run = InstrumentConfiguration(name="field", valid_from="2025-01-01",
    ...     valid_until="2025-02-01", event="deployment", label="North",
    ...     location="Base", continuity="A", reference="log 3")
    >>> meter = InstrumentHistory("G7", "ScintrexCG-5", "007", [run])
    >>> meter.at("2025-01-02").label
    'North'
    """

    id: str
    model: str
    serial: str
    configurations: tuple[InstrumentConfiguration, ...]

    def __post_init__(self):
        for name in ("id", "model", "serial"):
            object.__setattr__(self, name, _label(getattr(self, name), name))
        rows = tuple(self.configurations)
        if not rows or not all(isinstance(c, InstrumentConfiguration) for c in rows):
            raise ValueError("Supply dated instrument configurations")
        ordered = tuple(sorted(rows, key=lambda c: c.valid_from))
        used = {ordered[0].continuity}
        for left, right in zip(ordered[:-1], ordered[1:], strict=True):
            if left.valid_until > right.valid_from:
                raise ValueError("Overlapping instrument configurations")
            if right.continuity == left.continuity:
                if right.event in ("repair", "reset"):
                    raise ValueError("Repair or reset requires a new continuity state")
            elif right.continuity in used:
                raise ValueError("Cannot restore a discontinued continuity state")
            if right.event == "relocation" and left.location == right.location:
                raise ValueError("A relocation must identify a changed location")
            if right.event == "rename" and left.label == right.label:
                raise ValueError("A rename must identify a changed label")
            used.add(right.continuity)
        object.__setattr__(self, "configurations", ordered)

    def at(self, start, end=None):
        """Resolve the configuration covering every observation in a span.

        Parameters
        ----------
        start, end : str or datetime
            First and last observed instants, both inclusive. Omit end
            for one instant. ISO dates and naive datetimes denote UTC.

        Returns
        -------
        InstrumentConfiguration
            The unique entry covering the full span.

        Raises
        ------
        ValueError
            For reversed times, missing coverage or a configuration change.
        """
        first = _epoch(start)
        last = first if end is None else _epoch(end)
        if last < first:
            raise ValueError("Reversed observation interval")
        for row in self.configurations:
            if row.valid_from <= first and last < row.valid_until:
                return row
        raise ValueError("No single instrument configuration covers the observations")

    def record(self):
        """Return a detached mapping for thegeodesy.data.records.save_record.

        Contains the physical identity, log references, UTC intervals and
        certificate identities. Keep measurement records separately.
        """
        return dict(
            schema="instrument-history/1",
            id=self.id,
            model=self.model,
            serial=self.serial,
            configurations=tuple(c._record() for c in self.configurations),
        )

    @classmethod
    def from_record(cls, record):
        """Restore an InstrumentHistory from a validated log mapping.

        Supply the output of 'record' or the corresponding loaded
        scientific record. Raise ValueError for an unsupported schema
        or an inconsistent history.
        """
        if (
            not isinstance(record, dict)
            or set(record) != {"schema", "id", "model", "serial", "configurations"}
            or record["schema"] != "instrument-history/1"
        ):
            raise ValueError("Unknown instrument history record")
        entries = record["configurations"]
        keys = {f.name for f in fields(InstrumentConfiguration)}
        if not isinstance(entries, (tuple, list)) or any(
            not isinstance(row, dict)
            or set(row) != keys
            or not isinstance(row["calibrations"], (list, tuple))
            for row in entries
        ):
            raise ValueError("Invalid instrument configuration record")
        try:
            rows = tuple(InstrumentConfiguration(**row) for row in entries)
        except TypeError as exc:
            raise ValueError("Invalid instrument configuration record") from exc
        return cls(record["id"], record["model"], record["serial"], rows)
