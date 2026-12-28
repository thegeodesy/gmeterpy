"""Dated residual scales on Scintrex indications in gravity units."""

from dataclasses import dataclass, field
from datetime import datetime
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from thegeodesy import u
from thegeodesy.metrology import Quantity

from gmeterpy.analysis.relative import _indications_ugal
from gmeterpy.analysis.vertical import LevelledTraverse, _height
from gmeterpy.survey import RelativeTraverse
from gmeterpy.survey.relative import _label

if TYPE_CHECKING:
    from .noise import NoiseAssignment


def _utc(stamp):
    if isinstance(stamp, str):
        datetime.fromisoformat(stamp)
    if not isinstance(stamp, (str, datetime)) or pd.isna(stamp):
        raise ValueError("Expected a dated UTC calibration boundary")
    time = pd.Timestamp(stamp)
    return time.tz_localize("UTC") if time.tz is None else time.tz_convert("UTC")


@dataclass(frozen=True, slots=True, kw_only=True)
class ScaleCalibration:
    """Document one multiplicative residual scale and its validity.

    Parameters
    ----------
    meter : tuple of str
        Exact (model, serial) from ``RelativeTraverse.meter``.
    configuration : str
        Deployment setting to which the document applies.
    certificate_id, version, reference : str
        Document identifier, revision and source or derivation.
    valid_from, valid_until : str or datetime
        Inclusive start and exclusive end. ISO dates and naive times
        denote UTC. Offset-aware times are converted to UTC.
    factor : thegeodesy.metrology.Quantity
        Positive scalar ratio of reference interval to indicated interval.
        Reuse the same quantity to propagate shared calibration error.
        An unknown uncertainty remains unresolved.
    basis : {'starting', 'corrected'}
        Scale the reconstructed starting channel ``g`` or the pre-drift
        import result ``g_result`` including its active additive terms.
    contributors : iterable of str, optional
        IDs used to estimate the scale. Reusing them as field evidence
        is rejected. Empty by default for an external certificate.
    source_rows : iterable of (str, int), optional
        Source digest and original line per input, when available.
        Include these to catch a renumbered import of the same file.

    Raises
    ------
    ValueError
        For missing identifiers, invalid intervals, units, scale or basis.

    Notes
    -----
    This factor operates on indications already expressed in gravity
    units. It does not replace a factory conversion from instrument counts.
    Neither the serial nor a matching document label creates correlation.
    """

    meter: tuple[str, str]
    configuration: str
    certificate_id: str
    version: str
    reference: str
    valid_from: datetime | str
    valid_until: datetime | str
    factor: Quantity
    basis: str
    contributors: tuple[str, ...] = ()
    source_rows: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        if (
            not isinstance(self.meter, tuple)
            or len(self.meter) != 2
            or self.meter[0] not in ("ScintrexCG-5", "ScintrexCG-6")
        ):
            raise ValueError("Expected a Scintrex model and serial")
        object.__setattr__(
            self, "meter", (self.meter[0], _label(self.meter[1], "serial"))
        )
        for name in ("configuration", "certificate_id", "version", "reference"):
            object.__setattr__(self, name, _label(getattr(self, name), name))
        start, end = _utc(self.valid_from), _utc(self.valid_until)
        if start >= end:
            raise ValueError("Expected an increasing validity interval")
        object.__setattr__(self, "valid_from", start)
        object.__setattr__(self, "valid_until", end)
        if self.basis not in ("starting", "corrected"):
            raise ValueError("Select the starting or corrected indication basis")
        if not isinstance(self.factor, Quantity) or self.factor.nominal.ndim != 0:
            raise ValueError("Expected a scalar factor with explicit uncertainty state")
        factor = self.factor.to(u.dimensionless)
        if factor.nominal.magnitude <= 0:
            raise ValueError("Expected a positive scale factor")
        object.__setattr__(self, "factor", factor)
        if isinstance(self.contributors, str):
            raise ValueError("Specify a sequence of contributor IDs")
        ids = tuple(_label(x, "contributor") for x in self.contributors)
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated contributor ID")
        object.__setattr__(self, "contributors", ids)
        sources = []
        for digest, line in self.source_rows:
            if isinstance(line, bool) or not isinstance(line, Integral) or line < 1:
                raise ValueError("Expected a positive source line")
            sources.append((_label(digest, "source"), int(line)))
        if len(set(sources)) != len(sources):
            raise ValueError("Repeated calibration source")
        object.__setattr__(self, "source_rows", tuple(sources))

    @property
    def key(self):
        """Physical meter, configuration, document and version."""
        return (*self.meter, self.configuration, self.certificate_id, self.version)


@dataclass(frozen=True, slots=True, eq=False)
class CalibratedTraverse:
    """Calibrated pre-drift indications with separate height transfers.

    ``indications`` is the vector at the sensor and ``values`` the vector
    at the reporting level. Both are downward positive in µGal and follow
    the original reading order, retaining rejected rows.
    """

    levels: LevelledTraverse
    calibration: ScaleCalibration
    indications: Quantity = field(repr=False)
    noise: "NoiseAssignment | None" = field(default=None, repr=False)

    @property
    def traverse(self):
        """Original reviewed traverse."""
        return self.levels.traverse

    def instrument_configuration(self, history):
        """Check the applied scale against the recorded deployment.

        Parameters
        ----------
        history : gmeterpy.survey.InstrumentHistory
            Log covering every reading of this CG-5 or CG-6 traverse.

        Returns
        -------
        gmeterpy.survey.InstrumentConfiguration
            Operating state with an explicit approval for the applied
            scale document and version.

        Raises
        ------
        ValueError
            For an inconsistent meter, state, date or certificate identity.
        """
        config = self.traverse.instrument_configuration(history)
        scale = self.calibration
        times = self.traverse.readings.table.utc
        if scale.meter != self.traverse.meter or not (
            scale.valid_from <= times.min() and times.max() < scale.valid_until
        ):
            raise ValueError("Inapplicable scale calibration")
        config._require("scale", history.serial, scale)
        return config

    @property
    def values(self):
        """Indications at the reporting level with first-order shared errors."""
        return self.indications + self.levels.correction

    @property
    def table(self):
        """Detached audit table including scale and height contributions in µGal."""
        record = self.calibration
        scale = self.indications - _indications_ugal(self.traverse.readings.gravity)
        data = self.levels.table.assign(
            calibration=[record.key] * len(self.traverse.readings.ids),
            scale_basis=record.basis,
            scale_factor=record.factor.nominal.magnitude,
            scale_ugal=scale.nominal.magnitude,
            calibrated_ugal=self.indications.nominal.magnitude,
            observed_ugal=self.values.nominal.magnitude,
        )
        if self.noise is not None:
            record = self.noise.record
            data["noise_reference"] = record.reference
            data["noise_record"] = [record.key] * len(data)
            data["installation_std_ugal"] = record.installation_std.m_as(u.uGal)
            data["serial_std_ugal"] = record.serial_std.m_as(u.uGal)
            data["reading_std_ugal"] = self.noise.reading.uncertainty.std.m_as(u.uGal)
        return data


def calibrate_traverse(
    traverse, certificates, *, configuration, height=None, height_datum=None
):
    """Apply a single applicable scale before adding the height transfer.

    Parameters
    ----------
    traverse : RelativeTraverse or LevelledTraverse
        Complete pre-drift observations. Supply prepared transfers for
        multiple sensor levels. A calibrated result cannot be scaled twice.
    certificates : iterable of ScaleCalibration
        Records to check against the physical meter, configuration and
        every UTC observation, including excluded rows.
    configuration : str
        Verified deployment setting for the full traverse.
    height : pint.Quantity, optional
        Exact common sensor height at all points for a traverse without
        transfers. Use ``transfer_traverse`` for uncertain installation heights.
    height_datum : str, optional
        Required local origin for that common height. Omit both height
        arguments for a LevelledTraverse.

    Returns
    -------
    CalibratedTraverse
        Imported gravity plus (factor − 1) times the selected indication,
        followed by any signed height correction. Imported additive terms
        are fixed. The reading error acts on the indication in either basis.

    Raises
    ------
    ValueError
        For gaps, overlaps, a calibration change during the traverse,
        reused contributors, active drift or contradictory geometry.
        Review a scale change as a possible new instrument state.
    """
    if isinstance(traverse, RelativeTraverse):
        if not isinstance(height, u.Quantity):
            raise ValueError("Specify a fixed common height or prepare transfers")
        target = _height(height)
        count = len(traverse.readings.ids)
        levels = LevelledTraverse(
            traverse,
            Quantity.exact(np.full(count, target.nominal.magnitude) * u.m),
            target,
            _label(height_datum, "height datum"),
            Quantity.exact(np.zeros(count) * u.uGal),
            (),
        )
    elif (
        isinstance(traverse, LevelledTraverse)
        and height is None
        and height_datum is None
    ):
        levels = traverse
    else:
        raise ValueError("Use one uncalibrated traverse and specify geometry once")
    rows = levels.traverse.readings
    if set(rows.active_corrections).intersection(
        {"c_drift", "c_height", "c_scale", "c_calibr"}
    ):
        raise ValueError(
            "Start with pre-drift indications before height or scale corrections"
        )
    configuration = _label(configuration, "configuration")
    table = rows.table
    matches = []
    for record in certificates:
        if not isinstance(record, ScaleCalibration):
            raise ValueError("Expected ScaleCalibration records")
        if (
            record.meter == levels.traverse.meter
            and record.configuration == configuration
        ):
            start, end = table.utc.min(), table.utc.max()
            if record.valid_from <= end and record.valid_until > start:
                matches.append(
                    (record, record.valid_from <= start and record.valid_until > end)
                )
    if len(matches) != 1 or not matches[0][1]:
        raise ValueError("Need exactly one calibration covering the entire traverse")
    calibration = matches[0][0]
    evidence = set(zip(table.source, table.source_line, strict=True))
    if set(rows.ids).intersection(calibration.contributors) or evidence.intersection(
        calibration.source_rows
    ):
        raise ValueError("Calibration reuses field observations")

    indications = _scaled(_indications_ugal(rows.gravity), table, calibration)
    return CalibratedTraverse(levels, calibration, indications)


def _scaled(result, table, calibration):
    basis = result
    if calibration.basis == "starting":
        additions = (table.g_result - table.g).to_numpy() * u.mGal
        basis = result - _indications_ugal(additions)
    return result + basis * (calibration.factor - 1)
