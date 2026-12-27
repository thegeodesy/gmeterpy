"""External pressure sampled at GABL drop epochs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from astropy.time import Time
from scipy import sparse

import gmeterpy.units as u
from gmeterpy.uncertainty import Quantity
from gmeterpy.uncertainty.quantity import _combine

_DAY_NS = 86_400_000_000_000


def _epochs(value):
    if isinstance(value, pd.DatetimeIndex):
        if value.hasnans:
            raise ValueError("Missing pressure or drop epoch")
        if value.tz is not None:
            value = value.tz_convert(None)
        value = Time(value.to_numpy(), format="datetime64", scale="utc")
    if not isinstance(value, Time):
        raise TypeError("Expected astropy Time or a pandas DatetimeIndex")
    if value.scale not in ("utc", "tai", "tt"):
        raise ValueError("Use UTC, TAI or TT epochs for pressure alignment")
    if value.ndim != 1 or not value.size or np.any(value.mask):
        raise ValueError("Expected a nonempty vector of unmasked epochs")
    return value


def _elapsed(time, origin):
    # Keep the integral days separate. A single Julian date, or even a
    # long span in float seconds, can lose the order of close observations.
    dt = time.tai - origin.tai
    if np.any(np.abs(dt.jd1) > np.iinfo(np.int64).max // _DAY_NS - 1):
        raise ValueError("Time span exceeds the nanosecond range")
    return dt.jd1.astype(np.int64) * _DAY_NS + np.rint(dt.jd2 * _DAY_NS).astype(
        np.int64
    )


def _gap_limit(value):
    if not isinstance(value, u.Quantity) or not value.isscalar:
        raise TypeError("Supply a scalar max_gap with time units")
    ns = value.to_value(u.ns)
    if np.any(getattr(value, "mask", False)) or not np.isfinite(ns) or np.rint(ns) < 1:
        raise ValueError("Expected a positive finite max_gap at nanosecond resolution")
    return int(np.rint(ns))


@dataclass(frozen=True, slots=True, eq=False, init=False)
class PressureSeries:
    """Timed absolute pressure readings with shared uncertainty sources.

    Parameters
    ----------
    time : astropy.time.Time or pandas.DatetimeIndex
        Strictly increasing UTC, TAI or TT sample epochs. A naive pandas
        index is UTC. A timezone-aware index is converted to UTC.
    pressure : gmeterpy.Quantity or astropy.units.Quantity
        Positive absolute pressures, one per epoch, in any pressure unit.
        Astropy values are exact. Use `gmeterpy.Quantity` to declare
        measurement errors or unknown uncertainty.
    sample_ids : sequence of str, optional
        Unique, nonblank identifiers. Defaults to zero-based row numbers
        expressed as strings.
    reference : str, optional
        Description of the source or calibration, empty by default.

    Raises
    ------
    TypeError
        For unsupported times or pressures without units.
    ValueError
        If an epoch, sample, identifier or pressure unit is invalid.

    Examples
    --------
    The two interpolated pressures use the same samples, so their difference
    has zero uncertainty.

    >>> import pandas as pd
    >>> from astropy import units as u
    >>> from gmeterpy import Quantity
    >>> from gmeterpy.meters.gabl import PressureSeries
    >>> epochs = pd.date_range("2025-01-01", periods=3, freq="30s")
    >>> p = Quantity([990., 994.] * u.hPa, uncertainty=0.2)
    >>> series = PressureSeries(epochs[::2], p)
    >>> mid = series.align(epochs[[1, 1]], max_gap=1*u.min)
    >>> mid.nominal.value.tolist()
    [992.0, 992.0]
    >>> float((mid[0] - mid[1]).uncertainty.std.value)
    0.0
    """

    _time: Time
    pressure: Quantity
    sample_ids: tuple[str, ...]
    reference: str

    def __init__(self, time, pressure, *, sample_ids=None, reference=""):
        time = _epochs(time).copy()
        elapsed = _elapsed(time, time[0])
        if np.any(elapsed[1:] <= elapsed[:-1]):
            raise ValueError(
                "Pressure epochs must increase strictly at nanosecond resolution"
            )

        if isinstance(pressure, u.Quantity):
            pressure = Quantity.exact(pressure)
        if not isinstance(pressure, Quantity):
            raise TypeError("Supply pressure values with physical units")
        values = pressure.nominal.to_value(u.Pa)
        if values.shape != time.shape or np.any(values <= 0):
            raise ValueError("Expected one positive absolute pressure per epoch")
        if sample_ids is None:
            sample_ids = map(str, range(len(time)))
        if isinstance(sample_ids, str):
            raise TypeError("Supply a sequence of pressure sample IDs")
        ids = tuple(sample_ids)
        if (
            len(ids) != len(time)
            or any(not isinstance(k, str) or not k.strip() for k in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Supply one unique, nonblank pressure sample ID per epoch")
        if not isinstance(reference, str):
            raise TypeError("Expected a pressure reference string")
        object.__setattr__(self, "_time", time)
        object.__setattr__(self, "pressure", pressure)
        object.__setattr__(self, "sample_ids", ids)
        object.__setattr__(self, "reference", reference)

    @property
    def time(self) -> Time:
        """Independent copy of the sample epochs in their input scale."""
        return self._time.copy()

    def align(self, time, *, max_gap) -> Quantity:
        """Interpolate pressure and propagate the covariance of the samples.

        Parameters
        ----------
        time : astropy.time.Time or pandas.DatetimeIndex
            Nonempty target vector in any order. Repeated epochs are allowed.
            Time scales follow the same rules as the sample epochs.
        max_gap : astropy.units.Quantity
            Positive upper bound on elapsed time between bracketing samples.
            Exact matches require no interpolation and use a single sample.

        Returns
        -------
        gmeterpy.Quantity
            One pressure per target, in the source unit and target order.
            Linear weights act on both values and signed sensitivities.
            Timing and interpolation model errors are outside this calculation.

        Raises
        ------
        TypeError, ValueError
            For invalid epochs, missing units, an invalid gap limit,
            extrapolation or interpolation across a gap larger than allowed.

        Notes
        -----
        Elapsed TAI durations from the first sample and the gap bound are
        rounded to nanoseconds. For an interpolation matrix W and sample
        covariance C, the propagated covariance is W C W transpose.
        """
        values, _ = self._align(time, max_gap)
        return values

    def _align(self, time, max_gap):
        limit = _gap_limit(max_gap)
        source = _elapsed(self._time, self._time[0])
        target = _elapsed(_epochs(time), self._time[0])
        if np.any(target < 0) or np.any(target > source[-1]):
            raise ValueError("Pressure samples must bracket all drop epochs")

        right = np.searchsorted(source, target)
        left = np.where(source[right] == target, right, right - 1)
        gap = source[right] - source[left]
        if np.any(gap > limit):
            raise ValueError("Pressure interpolation interval exceeds max_gap")
        fraction = np.divide(
            target - source[left], gap, out=np.zeros(len(target)), where=gap != 0
        )

        # Each row has at most two nonzero entries. Never materialize the
        # covariance between all drop pairs to apply the interpolation.
        weights = sparse.csr_matrix(
            (
                np.column_stack((1 - fraction, fraction)).ravel(),
                np.column_stack((left, right)).ravel(),
                np.arange(0, 2 * len(target) + 1, 2),
            ),
            shape=(len(target), len(source)),
        )
        weights.sum_duplicates()
        nominal = self.pressure.nominal
        result = _combine(
            (weights @ nominal.value) * nominal.unit, (self.pressure, weights)
        )
        alignment = _Alignment(self, target, left, right, fraction, gap, limit)
        return result, alignment


@dataclass(frozen=True)
class _Alignment:
    series: PressureSeries
    target: np.ndarray
    left: np.ndarray
    right: np.ndarray
    fraction: np.ndarray
    gap: np.ndarray
    limit: int

    def check(self, time, order):
        if not np.array_equal(_elapsed(time, self.series._time[0]), self.target[order]):
            raise ValueError("Drop epochs changed. Repeat the pressure alignment.")

    def table(self, ids, order):
        keys = np.asarray(self.series.sample_ids)
        return pd.DataFrame(
            {
                "id": list(ids),
                "left_id": keys[self.left[order]],
                "right_id": keys[self.right[order]],
                "left_weight": 1 - self.fraction[order],
                "right_weight": self.fraction[order],
                "gap_s": self.gap[order] * 1e-9,
                "max_gap_s": self.limit / 1e9,
                "reference": self.series.reference,
            }
        )
