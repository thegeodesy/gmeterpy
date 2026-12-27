"""Dated, source-preserving calibration assignments for fitted GABL drops."""

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import sparse
from thegeodesy import u
from thegeodesy.metrology import Quantity, propagate

from gmeterpy.meters.gabl._pressure import FACTOR, PRESSURE

_PARAMETERS = {
    "laser_scale": (1, u.dimensionless),
    "clock_scale": (1, u.dimensionless),
    "barometer": (0, PRESSURE),
    "baro_factor": (0, FACTOR),
    "vacuum_pressure": (0, PRESSURE),
    "vacuum_coefficient": (0, FACTOR),
}


def _utc(value):
    if not isinstance(value, (str, datetime)):
        raise TypeError("Supply a datetime or ISO timestamp for calibration validity")
    if isinstance(value, str):
        # Exclude relative dates such as "today". Parse the original string
        # with pandas to retain any sub-microsecond digits.
        datetime.fromisoformat(value)
    epoch = pd.Timestamp(value)
    if pd.isna(epoch):
        raise ValueError("Missing calibration epoch")
    epoch = epoch.as_unit("ns")
    return epoch.tz_localize("UTC") if epoch.tz is None else epoch.tz_convert("UTC")


@dataclass(frozen=True, slots=True, kw_only=True)
class CalibrationCertificate:
    """Identify a dated calibration of one physical input to a reduction.

    Parameters
    ----------
    instrument, configuration : str
        Physical component identifier (e.g. a counter serial number) and
        its operating configuration. Both must match the declared deployment.
    parameter : str
        One of the six instrument inputs of `UncertaintyInputs`.
    certificate_id, version : str
        Nonblank document identifier and issue or revision identifier.
    valid_from, valid_until : datetime or str
        First applicable epoch and exclusive end as datetimes or ISO
        timestamps at nanosecond resolution. Naive timestamps are UTC.
        Offsets are converted to UTC.
    value : thegeodesy.metrology.Quantity
        Scalar uncertainty input for the existing reduction. Use a unit
        ratio for `laser_scale` and `clock_scale`, zero pressure for
        `barometer` and `vacuum_pressure`, or zero acceleration per
        pressure for `baro_factor` and `vacuum_coefficient`. Supply a
        standard uncertainty, leave it unknown or use `Quantity.exact`.
    reference : str, optional
        Source or calibration notes, empty by default.

    Raises
    ------
    TypeError, ValueError
        For invalid identifiers, epochs, units, shape or nominal value.

    Notes
    -----
    One value acts on every covered drop. Reuse the same quantity or a
    common component of it to retain correlation across certificates.
    The identifiers document provenance and do not create covariance.
    A changed nominal laser wavelength or counter frequency requires
    recalculation from the instrument observations.
    """

    instrument: str
    configuration: str
    parameter: str
    certificate_id: str
    version: str
    valid_from: datetime | str
    valid_until: datetime | str
    value: Quantity
    reference: str = ""

    def __post_init__(self):
        for name in ("instrument", "configuration", "certificate_id", "version"):
            label = getattr(self, name)
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"Expected a nonempty {name}")
        if not isinstance(self.reference, str):
            raise TypeError("Expected a calibration reference string")
        if self.parameter not in _PARAMETERS:
            raise ValueError(f"Unknown calibration parameter {self.parameter!r}")

        start, end = _utc(self.valid_from), _utc(self.valid_until)
        if start >= end:
            raise ValueError("Calibration validity requires valid_from < valid_until")
        object.__setattr__(self, "valid_from", start)
        object.__setattr__(self, "valid_until", end)

        if not isinstance(self.value, Quantity):
            raise TypeError(
                "Supply a thegeodesy.metrology.Quantity for the certificate value"
            )
        nominal, unit = _PARAMETERS[self.parameter]
        value = self.value.to(unit)
        if value.nominal.ndim != 0 or value.nominal.magnitude != nominal:
            raise ValueError(
                f"{self.parameter} requires a scalar with nominal value {nominal} in {unit}"
            )
        object.__setattr__(self, "value", value)


@dataclass(frozen=True, slots=True, kw_only=True)
class CalibrationSchedule:
    """Match a deployed component to certificates for one input by UTC epoch.

    Parameters
    ----------
    instrument, configuration : str
        Component identifier and configuration established for this
        occupation from the instrument log. Supplying a schedule declares
        this deployment. The reader cannot establish component identity
        from the station or check it against the instrument log.
    certificates : sequence of CalibrationCertificate
        One or more records in any order. Intervals may touch. Gaps are
        allowed only if no drop occurs there, including excluded drops.

    Raises
    ------
    ValueError
        For duplicate issues, overlapping validity, an empty schedule,
        mixed parameters or a deployment mismatch. Coverage is checked
        when estimating the occupation.
    TypeError
        If an entry is not a calibration certificate.

    Examples
    --------
    >>> from thegeodesy.metrology import Quantity
    >>> from gmeterpy.meters.gabl import CalibrationCertificate, CalibrationSchedule
    >>> record = CalibrationCertificate(
    ...     instrument="F12", configuration="counter A", parameter="clock_scale",
    ...     certificate_id="C24", version="1", valid_from="2025-01-01",
    ...     valid_until="2026-01-01", value=Quantity(1, uncertainty=5e-10))
    >>> schedule = CalibrationSchedule(
    ...     instrument="F12", configuration="counter A", certificates=[record])
    >>> schedule.parameter
    'clock_scale'
    """

    instrument: str
    configuration: str
    certificates: tuple[CalibrationCertificate, ...]

    def __post_init__(self):
        records = tuple(self.certificates)
        if not records:
            raise ValueError("Supply at least one calibration certificate")
        if any(not isinstance(item, CalibrationCertificate) for item in records):
            raise TypeError("Expected calibration certificates")
        records = tuple(sorted(records, key=lambda item: item.valid_from))
        seen = set()
        previous = None
        for record in records:
            if (
                record.instrument != self.instrument
                or record.configuration != self.configuration
            ):
                raise ValueError(
                    "Calibration does not match instrument and configuration"
                )
            if record.parameter != records[0].parameter:
                raise ValueError("Use a separate schedule for each parameter")
            key = record.certificate_id, record.version
            if key in seen:
                raise ValueError("Duplicate certificate ID and version")
            if previous is not None and previous.valid_until > record.valid_from:
                raise ValueError("Overlapping calibration validity intervals")
            seen.add(key)
            previous = record
        object.__setattr__(self, "certificates", records)

    @property
    def parameter(self) -> str:
        """Name of the calibrated field in `UncertaintyInputs`."""
        return self.certificates[0].parameter

    def _resolve(self, epochs, ids):
        """Broadcast one scalar source per certificate in observed row order."""
        if not isinstance(epochs, pd.DatetimeIndex) or epochs.hasnans:
            raise ValueError("Expected a valid UTC epoch for each GABL drop")
        times = (
            epochs.tz_localize("UTC") if epochs.tz is None else epochs.tz_convert("UTC")
        )
        times = times.as_unit("ns")
        intervals = pd.IntervalIndex.from_tuples(
            [(c.valid_from, c.valid_until) for c in self.certificates], closed="left"
        )
        indices = intervals.get_indexer(times)
        missing = np.flatnonzero(indices < 0)
        if missing.size:
            raise ValueError(
                f"No {self.parameter} calibration for drop {ids[missing[0]]!r}"
            )

        # Each column maps a single certificate into all of its rows. Signed
        # responses from shared sources accumulate before forming variances.
        paths = []
        for index in np.unique(indices):
            column = sparse.csr_matrix((indices == index).astype(float)[:, None])
            paths.append((self.certificates[index].value, column))
        nominal, unit = _PARAMETERS[self.parameter]
        values = propagate(np.full(len(ids), nominal) * unit, *paths)
        assignments = tuple(
            (key, epoch, self.certificates[i])
            for key, epoch, i in zip(ids, times, indices, strict=True)
        )
        return values, assignments


def assignment_table(assignments):
    """Summarize the records actually applied, including repeated drop epochs."""
    fields = [
        "parameter",
        "instrument",
        "configuration",
        "certificate_id",
        "version",
        "valid_from",
        "valid_until",
        "reference",
    ]
    return pd.DataFrame(
        [
            (key, epoch, *(getattr(record, name) for name in fields))
            for key, epoch, record in assignments
        ],
        columns=["id", "time", *fields],
    )
