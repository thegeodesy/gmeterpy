"""GABL occupation reduction from reviewed drops to the final gravity estimate."""

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import t, ttest_ind_from_stats

from gmeterpy.analysis import arithmetic_mean, weighted_mean


class OccupationResult(NamedTuple):
    """Intermediate tables, direction comparison and final occupation estimate."""

    seances: pd.DataFrame | None
    azimuths: pd.DataFrame
    directions: pd.DataFrame
    t_test: tuple[float, float, float, float, bool] | None
    final: pd.DataFrame


def t_statistics(x, stderr, n, alpha=0.05):
    """Return the legacy GABL test statistic, p-value, critical t, df and decision."""
    stderr = np.sqrt(stderr**2)
    std = stderr * np.sqrt(n)
    t_exp, pval = ttest_ind_from_stats(
        x[0], std[0], n[0], x[1], std[1], n[1], equal_var=False
    )
    # The report uses its own degrees of freedom. SciPy supplies the p-value.
    df = np.sum(stderr**2) / np.sum(stderr**2 / (n - 2))
    t_crit = t.ppf(1 - alpha / 2, df)
    passed = False
    if pval > alpha:
        passed = True
    return (t_exp, pval, t_crit, df, passed)


def mean_time(data):
    """Average the observation epochs relative to the earliest one."""
    return data.time.min() + (data.time - data.time.min()).mean()


def group_wmean(group, weighted=True):
    """Combine gravity and metadata for one GABL group."""
    data = group.g_result.values
    if len(data) == 1:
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

    mtime = mean_time(group)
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
            "accepted": group.accepted.sum(),
            "rejected": group.rejected.sum(),
        }
    )
    return results


def aggregate_drops(data, by=None, corrections=()):
    """Summarise accepted drops by group, retaining counts of rejected drops.

    Use the reviewed drop table with observation times in both its index and
    its time column. By default each series is identified within its session
    and azimuth. The named correction columns are included in the summary
    only. Gravity has already been corrected in g_result.
    """
    if by is None:
        by = ["seance", "azimuth", "series"]
    corrs = sorted(corrections)

    cols = [
        "seance",
        "azimuth",
        "series",
        "time",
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
        "accepted",
    ]

    series_rej = data.loc[~data.accepted, cols].groupby(by)
    series = data.loc[data.accepted, cols].groupby(by)

    srs_mean = series.mean(numeric_only=True)
    srs_mean["time"] = series.apply(
        lambda x: x.index.min() + (x.index - x.index.min()).to_series().mean()
    )
    srs_mean["stdev"] = series.g_result.std()
    srs_mean["err"] = series.g_result.sem()
    srs_mean["pres"] = series.pres.median()
    srs_mean["temp"] = series.temp.median()
    srs_mean["h_eff"] = series.h_eff.median()
    srs_mean["v0"] = series.v0.median()
    srs_mean["accepted"] = series.size()
    srs_mean["rejected"] = series_rej.size().reindex(srs_mean.index, fill_value=0)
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
    groups = data.groupby(by)
    result = groups.apply(group_wmean, weighted=True)
    result["set"] = groups.size()
    return result


def _direction_means(azimuths):
    pairs = {"n": "ns", "s": "ns", "w": "we", "e": "we"}
    groups = azimuths.set_index("azimuth").groupby(pairs)
    directions = groups.apply(group_wmean, weighted=False)
    directions["set"] = groups.set.sum()
    # The legacy report counts two azimuths even for an incomplete pair.
    directions["azimuths"] = 2
    directions.index.name = "azimuth"
    return directions.reset_index()


def process_occupation(means):
    """Combine the indexed group means returned by aggregate_drops.

    Session means are diagnostic. Each azimuth uses the original groups,
    then opposite azimuths and the resulting directions receive equal weights.
    """
    data = means.reset_index()
    seances = None
    if "seance" in means.index.names:
        seances = _weighted_groups(data, ["azimuth", "seance"])

    azimuths = _weighted_groups(data, "azimuth").reset_index()
    directions = _direction_means(azimuths)
    final = pd.DataFrame(group_wmean(directions, weighted=False).to_dict(), index=[0])
    final["set"] = directions.set.sum()
    final["azimuths"] = directions.azimuths.sum()

    t_test = None
    if len(directions) > 1:
        t_test = t_statistics(
            directions.g_result.values,
            directions.err.values,
            directions.accepted.values,
        )
        # Preserve the GABL error adjustment when the direction test fails.
        if not t_test[-1]:
            d = directions.g_result.values[0] - directions.g_result.values[1]
            final["err"] = 0.5 * np.sqrt(np.sum(directions.err.values**2) + d**2)

    return OccupationResult(seances, azimuths, directions, t_test, final)
