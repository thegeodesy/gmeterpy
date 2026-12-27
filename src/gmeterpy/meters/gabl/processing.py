"""GABL occupation reduction from reviewed drops to the final gravity estimate."""

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import t, ttest_ind_from_stats

from gmeterpy.analysis import arithmetic_mean, weighted_mean

_PAIRS = {"n": "ns", "s": "ns", "w": "we", "e": "we"}


class OccupationResult(NamedTuple):
    """Intermediate tables, direction comparison and final occupation estimate."""

    seances: pd.DataFrame | None
    azimuths: pd.DataFrame
    directions: pd.DataFrame
    t_test: tuple[float, float, float | None, float | None, bool] | None
    final: pd.DataFrame


def t_statistics(x, stderr, n, alpha=0.05):
    """Compare the two contributing GABL directions with Welch's test.

    Parameters
    ----------
    x, stderr : numpy.ndarray, shape (2,)
        Downward gravity estimates and their standard errors in µGal,
        in north–south and west–east order.
    n : numpy.ndarray, shape (2,)
        Number of accepted drops per direction, at least two each.
    alpha : float, optional
        Two-sided significance level, default 0.05.

    Returns
    -------
    tuple
        Statistic, two-sided p-value, legacy critical value, legacy degrees
        of freedom and whether the p-value exceeds alpha. The two legacy
        fields are None when either direction contains only two drops.
        The decision always uses SciPy's Welch p-value.

    Raises
    ------
    ValueError
        If a direction has fewer than two drops or both errors vanish.
    """
    if np.any(n < 2) or not np.any(stderr):
        raise ValueError(
            "The direction test requires two drops per direction and nonzero variance"
        )

    stderr = np.sqrt(stderr**2)
    std = stderr * np.sqrt(n)
    t_exp, pval = ttest_ind_from_stats(
        x[0], std[0], n[0], x[1], std[1], n[1], equal_var=False
    )
    # Only the legacy report, not the Welch decision, divides by n - 2.
    df = t_crit = None
    if np.all(n > 2):
        df = np.sum(stderr**2) / np.sum(stderr**2 / (n - 2))
        t_crit = t.ppf(1 - alpha / 2, df)
    return (t_exp, pval, t_crit, df, bool(pval > alpha))


def mean_time(data):
    """Average the observation epochs relative to the earliest one."""
    return data.time.min() + (data.time - data.time.min()).mean()


def group_wmean(group, weighted=True):
    """Combine GABL group estimates while retaining every drop count.

    Parameters
    ----------
    group : pandas.DataFrame
        Rows from the preceding reduction stage, with gravity, standard
        error and scatter in µGal and mean observation time in UTC.
    weighted : bool, optional
        Use inverse squared standard errors and external scatter by
        default. False gives equal weights and propagates independent
        errors when combining opposite azimuths or directions.

    Returns
    -------
    pandas.Series
        Combined estimate, uncertainty, mean metadata and totals. A single
        contributing row keeps its own uncertainty. Rows without accepted
        drops contribute only their rejection counts. When all rows are
        rejected the estimates and mean epoch are missing.
    """
    accepted = group.accepted.sum()
    rejected = group.rejected.sum()
    group = group.loc[group.accepted > 0]
    data = group.g_result.values

    if data.size == 0:
        g_result = err = stdev = np.nan
    elif len(data) == 1:
        g_result = data[0]
        err = group.err.values[0]
        stdev = group.stdev.values[0]
    elif weighted:
        g_result, err = weighted_mean(data, group.err.values, method="external")
        # GABL reports the scatter of an observation of average weight.
        stdev = err * np.sqrt(data.size)
    else:
        g_result, err = arithmetic_mean(data, group.err.values, method="propagated")
        stdev = np.std(data, ddof=1)

    mtime = mean_time(group) if data.size else pd.NaT
    results = pd.Series(
        {
            "g_result": g_result,
            "date": mtime,
            "time": mtime,
            "err": err,
            "stdev": stdev,
            "xp": group.xp.mean(),
            "yp": group.yp.mean(),
            "pres": group.pres.mean(),
            "temp": group.temp.mean(),
            "h_eff": group.h_eff.mean(),
            "v0": group.v0.mean(),
            "accepted": accepted,
            "rejected": rejected,
        }
    )
    return results


def _check_groups(data, by):
    """Validate group keys on a working copy before any pandas grouping."""
    if data.empty:
        raise ValueError("No GABL observations to process")

    for name in by:
        if name not in data or data[name].isna().any():
            raise ValueError(f"Missing GABL group identifier {name!r}")
        values = data[name]
        if pd.api.types.is_numeric_dtype(values):
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite GABL group identifier {name!r}")
        elif values.astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty GABL group identifier {name!r}")

    data["azimuth"] = data.azimuth.astype(str).str.strip().str.lower()
    unknown = ~data.azimuth.isin(_PAIRS)
    if unknown.any():
        raise ValueError(f"Invalid GABL azimuth {data.azimuth[unknown].iloc[0]!r}")

    if "seance" in data:
        directions = data.groupby("seance", observed=True).azimuth.nunique()
        if (directions > 1).any():
            raise ValueError(
                f"Multiple azimuths for GABL session {directions.idxmax()!r}"
            )


def _reviewed_drops(data, by):
    """Check every observation, including exclusions and unused group levels."""
    data = data.copy(deep=False)
    keys = [by] if isinstance(by, str) else by
    identity = ["seance", "series"]
    if "nn" in data:
        identity.append("nn")
    _check_groups(data, dict.fromkeys([*identity, "azimuth", *keys]))

    if "nn" in data and data.duplicated(identity).any():
        raise ValueError("Duplicate GABL drop number within a session and series")
    if not isinstance(data.index, pd.DatetimeIndex) or data.index.hasnans:
        raise ValueError("Expected a valid UTC timestamp for each GABL drop")
    if "accepted" not in data or not data.accepted.isin([True, False]).all():
        raise ValueError("Expected an accepted flag for each GABL drop")

    data["accepted"] = data.accepted.astype(bool)
    data["time"] = data.index
    return data


def _check_counts(summary, accepted, rejected):
    """Reconcile both totals independently before returning or writing results."""
    if (summary.accepted.sum(), summary.rejected.sum()) != (accepted, rejected):
        raise ValueError(
            "GABL accepted and rejected counts do not match the input drops"
        )


def aggregate_drops(data, by=None, corrections=()):
    """Summarise reviewed GABL drops without losing fully rejected groups.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per drop with a UTC DatetimeIndex. The columns seance,
        azimuth and series identify the group. A session must have one
        cardinal azimuth (n, s, e or w). The accepted flag selects finite
        corrected downward gravity values in g_result, in µGal. Supply
        doy, year, xp, yp, pres, temp, h_eff and v0 as in a fitted project.
    by : str or sequence of str, optional
        Grouping columns. Defaults to seance, azimuth and series. Include
        azimuth to use the result with process_occupation.
    corrections : iterable of str, optional
        Additional correction columns to average in µGal. Corrections
        have already been applied to g_result. The default includes none.

    Returns
    -------
    pandas.DataFrame
        One row per observed group, indexed by the grouping columns.
        The sample scatter and standard error are in µGal. A group with
        one accepted drop has no sample error. A fully rejected group
        retains its counts with missing estimates and UTC epoch.

    Raises
    ------
    ValueError
        If a grouping key, time or flag is invalid, or an accepted
        gravity is nonfinite. Run GABLProject.filter to screen such drops.

    Examples
    --------
    Reduce a synthetic north session. The excluded third drop remains
    in the occupation count and has no weight in the mean.

    >>> import pandas as pd
    >>> from gmeterpy.meters.gabl import aggregate_drops, process_occupation
    >>> drops = pd.DataFrame(
    ...     dict(seance="north_1", azimuth="n", series=1, doy=1, year=2025,
    ...          g_result=[980000001., 980000003., 980000090.],
    ...          accepted=[True, True, False], xp=0., yp=0., pres=750.,
    ...          temp=20., h_eff=0.8, v0=0.45),
    ...     index=pd.date_range("2025-01-01", periods=3, freq="10s"),
    ... )
    >>> result = process_occupation(aggregate_drops(drops))
    >>> result.final.g_result.item()
    980000002.0
    >>> result.final.rejected.item()
    1
    """
    if by is None:
        by = ["seance", "azimuth", "series"]
    elif not isinstance(by, str):
        by = list(by)

    data = _reviewed_drops(data, by)
    gravity = data.g_result.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(gravity[data.accepted]).all():
        raise ValueError("Accepted GABL gravity must be finite. Run filter() first.")

    data["g_result"] = gravity
    corrs = sorted(corrections)
    values = [
        "doy",
        "year",
        "g_result",
        *corrs,
        "xp",
        "yp",
        "pres",
        "temp",
        "h_eff",
        "v0",
    ]

    totals = data.groupby(by, observed=True).size()
    series = data.loc[data.accepted].groupby(by, observed=True)

    srs_mean = series[values].mean()
    srs_mean["time"] = series.time.agg(
        lambda times: times.min() + (times - times.min()).mean()
    )
    srs_mean["stdev"] = series.g_result.std()
    srs_mean["err"] = series.g_result.sem()
    srs_mean["pres"] = series.pres.median()
    srs_mean["temp"] = series.temp.median()
    srs_mean["h_eff"] = series.h_eff.median()
    srs_mean["v0"] = series.v0.median()

    srs_mean = srs_mean.reindex(totals.index)
    srs_mean["accepted"] = series.size().reindex(totals.index, fill_value=0)
    srs_mean["rejected"] = totals - srs_mean.accepted
    _check_counts(srs_mean, data.accepted.sum(), (~data.accepted).sum())

    cols = [
        "time",
        "doy",
        "year",
        "g_result",
        "stdev",
        "err",
        *corrs,
        "xp",
        "yp",
        "pres",
        "temp",
        "h_eff",
        "v0",
        "accepted",
        "rejected",
    ]

    return srs_mean[cols].sort_values("time")


def _weighted_groups(data, by):
    groups = data.groupby(by, observed=True)
    result = groups.apply(group_wmean, weighted=True)
    result["set"] = groups.accepted.agg(lambda n: (n > 0).sum())
    return result


def _direction_means(azimuths):
    groups = azimuths.set_index("azimuth").groupby(_PAIRS)
    directions = groups.apply(group_wmean, weighted=False)
    directions["set"] = groups.set.sum()
    directions["azimuths"] = groups.accepted.agg(lambda n: (n > 0).sum())
    directions.index.name = "azimuth"
    return directions.reset_index()


def _drop_weights(data, means, directions):
    """Expand the completed occupation's group weights in observation order."""
    # Weight the original groups across sessions for each azimuth. Scaling
    # by the smallest SEM cancels in the ratio and keeps a lone group's
    # share at one even if its inverse squared SEM would overflow.
    active = means.loc[means.accepted > 0]
    minimum = active.err.groupby(level="azimuth", observed=True).transform("min")
    precision = (minimum / active.err) ** 2
    totals = precision.groupby(level="azimuth", observed=True).transform("sum")
    group_share = precision / totals

    # Each represented direction gets an equal share. Divide it among
    # its contributing azimuths, then divide each group among its drops.
    bearings = directions.set_index("azimuth").azimuths
    pairs = active.index.get_level_values("azimuth").map(_PAIRS)
    pair_share = 1 / (bearings > 0).sum()
    azimuth_share = pair_share / bearings.loc[pairs].to_numpy()
    per_drop = azimuth_share * group_share / active.accepted

    # Epochs may repeat. Look up the actual averaging keys by row position
    # and leave rejected drops at zero, even in wholly rejected groups.
    accepted = data.accepted.to_numpy(dtype=bool)
    keys = data.loc[accepted, list(means.index.names)].copy()
    keys["azimuth"] = keys.azimuth.astype(str).str.strip().str.lower()
    index = pd.MultiIndex.from_frame(keys) if means.index.nlevels > 1 else keys.azimuth
    weights = np.zeros(len(data))
    weights[accepted] = per_drop.loc[index].to_numpy()
    return weights


def process_occupation(means):
    """Reduce reviewed group means to one downward gravity estimate.

    Parameters
    ----------
    means : pandas.DataFrame
        Output of aggregate_drops with azimuth in the index. Each contributing
        group must contain at least two accepted drops, finite gravity and
        a positive standard error in µGal.

    Returns
    -------
    OccupationResult
        Session diagnostics when available, azimuths, directions, optional
        Welch comparison and a one-row final table. The set and azimuths
        counts describe contributing groups and bearings. All rejection
        counts include groups without an estimate.

    Raises
    ------
    ValueError
        If group identities, counts or estimates are invalid or no drops
        contribute. A singleton requires an explicit change of grouping
        or a review of the drop decisions.

    Notes
    -----
    Azimuths use inverse-variance weights of the original groups across
    sessions. Opposite azimuths and then available directions receive equal
    weights. A lone azimuth represents its direction. The GABL discrepancy
    adjustment applies only when both directions contribute and the Welch
    comparison fails.
    """
    if "azimuth" not in means.index.names:
        raise ValueError("GABL group means must be indexed by azimuth")

    data = means.reset_index()
    _check_groups(data, means.index.names)
    if data.duplicated(list(means.index.names)).any():
        raise ValueError("Duplicate GABL group means")

    counts = data[["accepted", "rejected"]].to_numpy(dtype=float, na_value=np.nan)
    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
    ):
        raise ValueError("Expected nonnegative integer accepted and rejected counts")

    active = data.accepted > 0
    if not active.any():
        raise ValueError("No accepted GABL drops remain for the occupation")

    singleton = data.accepted == 1
    if singleton.any():
        key = means.index[singleton][0]
        raise ValueError(
            f"GABL group {key!r} has only one accepted drop. "
            "Review rejections or choose a coarser grouping with --mean-by."
        )

    gravity = data.g_result.to_numpy(dtype=float, na_value=np.nan)
    errors = data.err.to_numpy(dtype=float, na_value=np.nan)
    invalid = active & (~np.isfinite(gravity) | ~np.isfinite(errors) | (errors <= 0))
    if invalid.any():
        key = means.index[invalid][0]
        raise ValueError(
            f"GABL group {key!r} needs finite gravity and a positive finite standard error"
        )

    seances = None
    if "seance" in means.index.names:
        seances = _weighted_groups(data, ["azimuth", "seance"])

    azimuths = _weighted_groups(data, "azimuth").reset_index()
    directions = _direction_means(azimuths)
    final = pd.DataFrame(group_wmean(directions, weighted=False).to_dict(), index=[0])
    final["set"] = directions.set.sum()
    final["azimuths"] = directions.azimuths.sum()
    _check_counts(final, means.accepted.sum(), means.rejected.sum())

    t_test = None
    contributing = directions.loc[directions.accepted > 0]
    if len(contributing) > 1:
        t_test = t_statistics(
            contributing.g_result.values,
            contributing.err.values,
            contributing.accepted.values,
        )
        # Preserve the GABL error adjustment when the direction test fails.
        if not t_test[-1]:
            d = contributing.g_result.values[0] - contributing.g_result.values[1]
            final["err"] = 0.5 * np.sqrt(np.sum(contributing.err.values**2) + d**2)

    return OccupationResult(seances, azimuths, directions, t_test, final)
