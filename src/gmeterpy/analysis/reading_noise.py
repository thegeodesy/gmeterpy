"""Within-run precision of calibrated Scintrex readings before adjustment."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from thegeodesy import u
from thegeodesy.metrology import Quantity, magnitude_in

from .diagnostics import _inventory
from .loop_differences import _standard_errors
from .network import RelativeDesign


@dataclass(frozen=True, slots=True, eq=False)
class ReadingNoise:
    """Evidence on short-term scatter at the observed integration time.

    Attributes
    ----------
    groups : pandas.DataFrame
        Per meter, configuration, correction basis, integration period
        and median run cadence. The pooled estimate in µGal assumes
        independent readings at a constant level within each run.
        Native RMS indicators remain distinct from the observed scatter.
    runs, dates : pandas.DataFrame
        Reading IDs, support and sums of squared departures in µGal²,
        and estimates omitting each run or UTC date from the pool.
    pairs, lags : pandas.DataFrame
        Adjacent differences and summaries at actual UTC separations.
        The two-sample deviation is the RMS difference divided by √2.
        Correlation uses run-centred products divided by the geometric
        mean of the two sums of squares. Short runs impose dependence.
    differences : Quantity or None
        Later minus earlier values in µGal in pair order, including
        shared sources. None if no run contains two readings. Use
        ``differences.covariance(differences)`` for their joint covariance.
    """

    groups: pd.DataFrame
    runs: pd.DataFrame
    dates: pd.DataFrame
    pairs: pd.DataFrame
    lags: pd.DataFrame
    differences: Quantity | None


def _seconds(gap):
    if not isinstance(gap, u.Quantity) or gap.ndim != 0:
        raise TypeError("Supply max_gap as a scalar time interval")
    seconds = float(magnitude_in(gap, u.s))
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected a positive finite max_gap")
    return seconds


def _rms(data):
    x = data.dropna().to_numpy()
    return np.sqrt(x @ x / len(x)) if len(x) else np.nan


def _pool(runs):
    g = runs.groupby("group", sort=False)
    groups = g.agg(
        runs=("dof", "size"),
        readings=("count", "sum"),
        dof=("dof", "sum"),
        ss_ugal2=("ss_ugal2", "sum"),
        dates=("date", "nunique"),
    )
    groups["scatter_ugal"] = np.sqrt(groups.ss_ugal2 / groups.dof.where(groups.dof > 0))

    dates = (
        runs.groupby(["group", "date"], sort=False)
        .agg(dof=("dof", "sum"), ss_ugal2=("ss_ugal2", "sum"))
        .reset_index()
    )
    for data in (runs, dates):
        remaining = data.group.map(groups.dof) - data.dof
        ss = data.group.map(groups.ss_ugal2) - data.ss_ugal2
        data["omit_ugal"] = np.sqrt(ss.clip(lower=0) / remaining.where(remaining > 0))
    return groups.reset_index(), dates


def estimate_reading_noise(problem, *, max_gap):
    """Pool scatter of accepted readings within stable runs before fitting.

    Parameters
    ----------
    problem : RelativeDesign
        Bound Scintrex network, including at least one raw traverse.
        The selected pre-drift readings must be comparable within each
        run. Review changes of settings and known steps before pooling.
    max_gap : pint.Quantity
        Positive scalar time. Split on larger gaps, duplicate times, exclusions, UTC date,
        installation, integration or modelled step changes. A file boundary alone has
        no effect. The median observed spacing labels each run.

    Returns
    -------
    ReadingNoise
        Descriptive tables and signed first differences. Singletons
        have zero degrees of freedom and unknown cadence. The estimate
        is missing when no contrasts are available.

    Raises
    ------
    TypeError, ValueError
        For an incompatible design, gap or invalid integration period.

    Notes
    -----
    The pooled variance divides the sum of squared within-run departures
    by the sum of run sizes minus one per run. Drift and serial dependence
    can affect this estimate. A constant installation offset cancels.
    Runs sharing a calibration and configuration can pool across meter
    resets. Verify comparable acquisition conditions and inspect the
    actual lags within each median cadence group before use.
    This study estimates neither installation variance nor a duration
    scaling law. Weights, selections and meter history remain unchanged.

    Examples
    --------
    See the Scintrex guide for a worked
    ``estimate_reading_noise(design, max_gap=90*u.s)`` comparison.
    """
    if not isinstance(problem, RelativeDesign):
        raise TypeError("Expected a bound relative design")
    limit = _seconds(max_gap)
    rows = _inventory(problem)
    active = rows.loc[rows.accepted].reset_index(drop=True)
    if not (np.isfinite(active.dur) & (active.dur > 0)).all():
        raise ValueError("Expected positive integration durations")
    active["date"] = active.utc.dt.date
    step = np.zeros(len(active), dtype=bool)
    for shift in problem.model.shifts:
        after = active.meter.isin([shift.meter]) & (active.utc >= shift.at)
        step |= after.ne(after.shift(fill_value=False)).to_numpy()
    active["run"] = (
        step
        | active["number"].diff().ne(1)
        | active.installation.ne(active.installation.shift())
        | active["sample"].diff().ne(1)
        | active.accepted_gap_s.gt(limit)
        | active.accepted_gap_s.le(0)
        | active.date.ne(active.date.shift())
        | active.dur.diff().ne(0)
    ).cumsum()
    modes = {
        i.traverse.key: (
            i.traverse.readings.active_corrections,
            i.calibration.basis,
            i.calibration.key,
            float(i.calibration.factor.nominal.magnitude),
        )
        for i in problem.traverses
    }
    records = []
    pairs = []
    for run, r in active.groupby("run", sort=False):
        first = r.iloc[0]
        intervals = r.utc.diff().dt.total_seconds().iloc[1:]
        cadence = float(intervals.median()) if len(intervals) else None
        key = (
            first.meter,
            first.configuration,
            modes[first.traverse],
            float(first.dur),
            cadence,
        )
        y = r.observed_ugal.to_numpy()
        centred = y - y.mean()
        ss = centred @ centred
        records.append(
            dict(
                group=key,
                run=run,
                installation=first.installation,
                date=first.date,
                ids=tuple(r.id),
                count=len(y),
                dof=len(y) - 1,
                ss_ugal2=ss,
                scatter_ugal=np.sqrt(ss / (len(y) - 1)) if len(y) > 1 else np.nan,
            )
        )
        for j, i in enumerate(r.index[1:]):
            pairs.append((key, run, i, intervals.iloc[j], centred[j], centred[j + 1]))
    runs = pd.DataFrame(records)
    groups, dates = _pool(runs)
    for i, name in enumerate(
        ("meter", "configuration", "basis", "duration_s", "cadence_s")
    ):
        groups[name] = groups.group.str[i]
    active["group"] = active.run.map(runs.set_index("run").group)
    for name in ("stderr", "stdev"):
        field = active.get(name, pd.Series(np.nan, index=active.index))
        scale = field.where(np.isfinite(field) & (field >= 0)) * 1000
        grouped = scale.groupby(active.group, sort=False)
        groups[name + "_rms_ugal"] = groups.group.map(grouped.apply(_rms))
        groups[name + "_count"] = groups.group.map(grouped.count())

    data = pd.DataFrame(
        pairs, columns=["group", "run", "index", "lag_s", "left_ugal", "right_ugal"]
    )
    differences = None
    lag_rows = []
    if pairs:
        end = data.pop("index").to_numpy()
        differences = problem.values[end] - problem.values[end - 1]
        data["start_id"] = active.id.to_numpy()[end - 1]
        data["end_id"] = active.id.to_numpy()[end]
        data["delta_ugal"] = differences.nominal.magnitude
        data["std_ugal"] = _standard_errors(differences)
        for (key, lag), p in data.groupby(["group", "lag_s"], sort=False):
            a, b = p.left_ugal.to_numpy(), p.right_ugal.to_numpy()
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            lag_rows.append(
                (
                    key,
                    lag,
                    len(p),
                    _rms(p.delta_ugal) / np.sqrt(2),
                    a @ b / norm if norm > 0 and len(p) > 1 else np.nan,
                )
            )
    else:
        data = data.drop(columns="index").assign(
            start_id=[], end_id=[], delta_ugal=[], std_ugal=[]
        )
    lags = pd.DataFrame(
        lag_rows, columns=["group", "lag_s", "pairs", "two_sample_ugal", "correlation"]
    )
    return ReadingNoise(groups, runs, dates, data, lags, differences)
