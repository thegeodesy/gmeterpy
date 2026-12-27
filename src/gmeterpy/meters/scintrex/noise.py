"""Dated uncertainty assignments for calibrated Scintrex observations."""

from dataclasses import dataclass, field, replace
from datetime import datetime

import numpy as np
from thegeodesy import u
from thegeodesy.metrology import Quantity, QuantityState

from gmeterpy.analysis.relative import _indications_ugal
from gmeterpy.survey.relative import _label

from .calibration import CalibratedTraverse, _scaled, _utc


def _scale(value, unit, name, *, positive=False):
    if not isinstance(value, u.Quantity) or value.ndim != 0:
        raise TypeError(f"Supply a scalar {name} with physical units")
    converted = value.to(unit).copy()
    if (
        not np.isfinite(converted.magnitude)
        or converted.magnitude < 0
        or (positive and converted.magnitude == 0)
    ):
        raise ValueError(f"Invalid {name}")
    converted.magnitude.setflags(write=False)
    return converted


@dataclass(frozen=True, slots=True, kw_only=True)
class NoiseRecord:
    """Document a fixed working model for one meter and field procedure.

    Parameters
    ----------
    meter : tuple of str
        Physical Scintrex model and serial from the traverse.
    configuration, reference : str
        Calibration configuration including acquisition mode, and the
        source, revision and assumptions supporting this noise model.
    valid_from, valid_until : str or datetime
        Inclusive start and exclusive end, ISO strings or datetimes.
        Naive timestamps denote UTC.
    duration : pint.Quantity
        Positive integration duration of each recorded reading.
    installation_std : pint.Quantity
        Nonnegative standard deviation of independent installation
        offsets shared within each setup. Supply zero explicitly if
        conditioning on no installation error.
    reading_std : pint.Quantity, optional
        Positive independent standard deviation to use only when the
        original independent reading error is entirely unknown. Omit
        to retain the existing errors at the nominal calibration scale.
    serial_std, decay : pint.Quantity, optional
        Nonnegative standard deviation of additional serial variation
        (default zero) and positive exponential decay time required
        exactly when this variation is present.

    Notes
    -----
    Supply all gravity terms in calibrated units, e.g. µGal. Use
    independent evidence for each contribution. Review its provenance
    separately. A reference string cannot establish independence. A
    model estimated on these same observations gives a conditional
    sensitivity study only. The components are
    additive, mutually independent, and independent across setups.
    These are assumptions to test, including for long gaps. Any
    uncertainty of the adopted standard deviations is excluded.
    """

    meter: tuple[str, str]
    configuration: str
    reference: str
    valid_from: datetime | str
    valid_until: datetime | str
    duration: u.Quantity
    installation_std: u.Quantity
    reading_std: u.Quantity | None = None
    serial_std: u.Quantity = field(default_factory=lambda: 0 * u.uGal)
    decay: u.Quantity | None = None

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
        for name in ("configuration", "reference"):
            object.__setattr__(self, name, _label(getattr(self, name), name))
        for name in ("valid_from", "valid_until"):
            object.__setattr__(self, name, _utc(getattr(self, name)))
        if self.valid_until <= self.valid_from:
            raise ValueError("Expected an increasing noise validity interval")
        for name, unit, positive in (
            ("duration", u.s, True),
            ("installation_std", u.uGal, False),
            ("reading_std", u.uGal, True),
            ("serial_std", u.uGal, False),
            ("decay", u.s, True),
        ):
            value = getattr(self, name)
            if value is None and name in ("reading_std", "decay"):
                continue
            object.__setattr__(self, name, _scale(value, unit, name, positive=positive))
        if (self.serial_std.magnitude > 0) != (self.decay is not None):
            raise ValueError("Specify a decay time only with a positive serial_std")

    @property
    def key(self):
        """Identity, evidence, UTC coverage and normalized SI time and µGal scales."""
        return (
            *self.meter,
            self.configuration,
            self.reference,
            self.valid_from.isoformat(),
            self.valid_until.isoformat(),
            *(
                None if x is None else float(x.magnitude)
                for x in (
                    self.duration,
                    self.reading_std,
                    self.installation_std,
                    self.serial_std,
                    self.decay,
                )
            ),
        )


@dataclass(frozen=True, slots=True, eq=False)
class NoiseAssignment:
    """Selected record and independent, installation and serial components in µGal."""

    record: NoiseRecord
    reading: Quantity
    installation: Quantity
    serial: Quantity


def _serial_weights(seconds, decay_seconds):
    """Lag-one correlation and innovation scale for each interval in seconds."""
    lag = np.diff(seconds) / decay_seconds
    return np.exp(-lag), np.sqrt(-np.expm1(-2 * lag))


def _serial(table, record):
    """Stationary exponential process with independent innovations per setup."""
    if record.decay is None:
        return Quantity.exact(np.zeros(len(table)) * u.uGal)
    values = {}
    for _, rows in table.groupby("setup", sort=False):
        times = (rows.utc - rows.utc.iloc[0]).dt.total_seconds().to_numpy()
        innovations = Quantity(
            np.zeros(len(rows)) * u.uGal,
            uncertainty=record.serial_std,
            name="serial innovation",
        )
        memory, scale = _serial_weights(times, record.decay.m_as(u.s))
        current = innovations[0]
        for i, j in enumerate(rows.index):
            if i:
                current = current * memory[i - 1] + innovations[i] * scale[i - 1]
            values[j] = current
    return Quantity.stack(values[k] for k in range(len(values)))


def _unassigned(rows):
    """Only a distinct unresolved native reading error may be filled."""
    counts = np.zeros(len(rows.ids), dtype=int)
    for effect in QuantityState.capture(rows.gravity).effects:
        counts += np.diff(effect.indptr)
        if (
            effect.known
            or effect.name != "reading"
            or not np.all(np.diff(effect.indptr) <= 1)
            or len(set(effect.indices)) != len(effect.indices)
        ):
            return False
    return bool(np.all(counts == 1))


def apply_noise(item, records):
    """Attach one reviewed record to a complete calibrated traverse.

    Parameters
    ----------
    item : CalibratedTraverse
        Raw calibrated observations before drift fitting, without an
        earlier noise assignment. Retains the original source records.
    records : iterable of NoiseRecord
        Select by physical meter, configuration, integration time and
        full UTC span, including rejected readings.

    Returns
    -------
    CalibratedTraverse
        New prepared input with unchanged nominal values. Inspect
        ``noise.record`` and ``table`` for the adopted components. Reuse
        this result for all revisions to retain the same sources.

    Raises
    ------
    ValueError
        If coverage is incomplete or ambiguous, reading precision
        would be overwritten, or no independent errors are available.

    Notes
    -----
    For observations at t and s on the same setup, the additional
    covariance in µGal² is the installation variance plus the serial
    variance times exp(−|t−s|/decay). A time gap does not create an
    independent installation. Full covariance weighting uses this
    structure. Reading weights use the independent part only.

    Examples
    --------
    See the Scintrex guide for a dated ``apply_noise(item, records)``
    example with full covariance weighting.
    """
    if not isinstance(item, CalibratedTraverse) or item.noise is not None:
        raise ValueError("Start with a calibrated traverse without a noise assignment")
    rows = item.traverse.readings
    table = rows.table.sort_values("number")
    start, end = table.utc.min(), table.utc.max()
    choices = []
    for r in records:
        if not isinstance(r, NoiseRecord):
            raise TypeError("Expected NoiseRecord entries")
        if (
            r.meter == item.traverse.meter
            and r.configuration == item.calibration.configuration
            and r.valid_from <= end
            and r.valid_until > start
            and np.isclose(
                table.dur, r.duration.magnitude, rtol=4 * np.finfo(float).eps, atol=0
            ).all()
        ):
            choices.append(r)
    if (
        len(choices) != 1
        or choices[0].valid_from > start
        or choices[0].valid_until <= end
    ):
        raise ValueError(
            "Need one noise record covering the full traverse and duration"
        )
    record = choices[0]
    raw = _indications_ugal(rows.gravity)
    if record.reading_std is None:
        if raw.uncertainty.missing:
            raise ValueError("Supply reading_std for missing independent errors")
        reading = (raw - raw.nominal) * item.calibration.factor.nominal
        sensor = item.indications
    else:
        if not _unassigned(rows):
            raise ValueError("Cannot replace existing reading uncertainties")
        white = Quantity(
            np.zeros(len(table)) * u.uGal,
            uncertainty=record.reading_std,
            name="independent reading",
        )
        reading = white[np.argsort(table.index)]
        sensor = (
            _scaled(Quantity.exact(raw.nominal), rows.table, item.calibration) + reading
        )

    offsets = Quantity(
        np.zeros(table.setup.nunique()) * u.uGal,
        uncertainty=record.installation_std,
        name="installation",
    )
    installation = offsets[rows.table.setup.to_numpy(dtype=int) - 1]
    serial = _serial(table, record)
    return replace(
        item,
        noise=NoiseAssignment(record, reading, installation, serial),
        indications=sensor + installation + serial,
    )
