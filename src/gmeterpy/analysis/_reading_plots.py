"""Panels for the historical relative reading fit."""

import matplotlib.dates as dates
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from gmeterpy.analysis import rms


def autocorrelation_plot(series, ax, **kwds):
    n = len(series)
    data = np.asarray(series)
    mean = np.mean(data)
    c0 = np.sum((data - mean) ** 2) / float(n)

    def r(h):
        return ((data[: n - h] - mean) * (data[h:] - mean)).sum() / float(n) / c0

    x = series.index.to_pydatetime()
    y = [r(xi) for xi in np.arange(n) + 1] if c0 > 0 else np.full(n, np.nan)
    z95 = 1.959963984540054
    z99 = 2.5758293035489004

    repeat = lambda k: np.repeat(k, len(x))

    y99 = repeat(z99 / np.sqrt(n))
    y95 = repeat(z95 / np.sqrt(n))

    ax.plot(x, y99, color="grey")
    ax.plot(x, y95, linestyle="--", color="grey")
    ax.axhline(y=0.0, color="black")
    ax.plot(x, -y95, linestyle="--", color="grey")
    ax.plot(x, -y99, color="grey")
    ax.set_ylim([-1, 1])
    ax.set_ylabel("Autocorrelation")
    ax.plot(x, y, **kwds)
    if "label" in kwds:
        ax.legend()
    ax.grid()
    return ax


def plot_error(series, ax):
    ax.vlines(series.index.to_pydatetime(), [0], series.values, "k", linestyle="solid")
    ax.yaxis.set_major_locator(ticker.LinearLocator(5))
    ax.set_ylabel(r"Error ($\mu$Gal)")
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    ax.grid()
    ax.set_ylim([0, series.max()])

    return ax


def plot_temperature(in_temp, out_temp, ax):
    lns1 = ax.plot(in_temp.index.to_pydatetime(), in_temp.values, "k.", label="in_temp")
    ax.yaxis.set_major_locator(ticker.LinearLocator(3))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax.set_ylabel("Inside temp. (mK)")

    if out_temp is not None:
        ax2 = ax.twinx()
        lns2 = ax2.plot(
            out_temp.index.to_pydatetime(), out_temp.values, "kx", label="out_temp"
        )
        ax2.yaxis.set_major_locator(ticker.LinearLocator(3))
        ax2.set_ylabel("Outside temp. (C$^o$)")

        lns = lns1 + lns2
        labs = [l.get_label() for l in lns]
        legend = ax2.legend(lns, labs, loc=2, ncol=2, fontsize=11)
        legend.get_frame().set_facecolor("w")
    else:
        legend = ax.legend(loc=2, ncol=1, fontsize=11)

    ax.grid()
    legend.get_frame().set_facecolor("w")

    return ax


def plot_tilts(tilt_x, tilt_y, ax):
    ax.plot(tilt_x.index.to_pydatetime(), tilt_x.values, "k.", label="tilt_x")
    ax.plot(tilt_y.index.to_pydatetime(), tilt_y.values, "kx", label="tilt_y")

    max_tilt = max([abs(tilt_x).max(), abs(tilt_y).max()])

    if max_tilt <= 20:
        ax.axhline(y=10, color="k", linestyle="--")
        ax.axhline(y=-10, color="k", linestyle="--")
        ax.set_ylim([-20, 20])
    else:
        ax.axhline(y=20, linewidth=2, color="r")
        ax.axhline(y=-20, linewidth=2, color="r")

    ax.yaxis.set_major_locator(ticker.FixedLocator(range(-25, 25, 5), nbins=5))

    ax.set_ylabel("Tilt [arcsec]")

    ax.grid()
    legend = ax.legend(loc=2, ncol=2, fontsize=11)
    legend.get_frame().set_facecolor("w")

    return ax


def plot_setup(data, ax):
    c = pd.Categorical(data.name)

    for i, group in data.groupby("setup"):
        xm = group.index.mean()
        yi = np.squeeze(c.categories.get_indexer(group.name.unique()) + 1)
        xb, xe = group.index[[0, -1]].to_pydatetime()

        ax.plot([xb, xe], [yi, yi], "k", [xb, xe], [yi, yi], "k|")
        ax.plot([xb, xb], [0, yi], "k-", [xe, xe], [0, yi], "k-")
        ax.text(
            xm,
            yi,
            int(i),
            bbox=dict(facecolor="white", edgecolor="black", linestyle="solid"),
            horizontalalignment="center",
        )

    ax.set_yticks(np.arange(1, len(c.categories) + 1), c.categories)
    ax.set_ylim([0.5, len(c.categories) + 0.5])

    return ax


def plot_truncate(series, axes):
    for ax in axes:
        for _i, group in series.groupby(series):
            xmin = group.index.min().to_pydatetime()
            xmax = group.index.max().to_pydatetime()
            ax.axvline(xmin, ls="--", color="k")
            ax.axvline(xmax, ls="--", color="k")
            ax.axvspan(xmin, xmax, alpha=0.15, color="0.5")

    return axes


def plot_drift(drift, ax):
    start, end = drift.readings.data.sort_index().index[[0, -1]]
    x = pd.date_range(start=start, end=end, freq="min")
    y = -drift.drift()(x.to_julian_date() - drift.t0) * 1e3

    ax.plot(x, y, "k", label="")
    ax.yaxis.set_major_locator(ticker.LinearLocator(5))
    if y.min() < y.max():
        ax.set_ylim([y.min(), y.max()])
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    ax.set_ylabel(r"Gravity [$\mu$Gal]")

    ax2 = ax.twinx()
    fitted = drift.readings.data.assign(resid=drift.res.resid.values)
    for _i, group in fitted.groupby("setup"):
        ax2.plot(group.index.to_pydatetime(), group.resid * 1000, "k-")

    ax2.set_ylim([-10, 10])
    ax2.yaxis.set_major_locator(ticker.LinearLocator(5))
    ax2.set_ylabel(r"Residuals [$\mu$Gal]")

    ax.grid()

    # residual statistics
    stats = drift.res.resid.describe()[["mean", "min", "max"]]
    stats["rms"] = rms(drift.res.resid)
    title = "Resid. stats.: "
    for n, x in zip(stats.index, stats.values, strict=False):
        title += rf"{n} = {x * 1000:.1f} $\mu$Gal   "

    ax.set_title(title)
    ax.xaxis.set_major_formatter(dates.DateFormatter("%H:%M"))

    return ax


def plot_loop_processing(original, fit):
    data = original.data
    selected = fit.readings.data
    fig = Figure(figsize=(10, 10))
    setup, error, temp, tilts, drift, correlation = fig.subplots(6, 1)

    setup.set_title(f"Date: {data.index[0].date()}", loc="left", fontsize=11)
    setup.set_title(
        f"Gravimeter: {data.meter_name.iloc[0]} # {data.meter_sn.iloc[0]}",
        loc="right",
        fontsize=11,
    )
    plot_setup(data[["setup", "name"]], ax=setup)
    if "stderr" in data:
        stderr = data.stderr
    else:
        stderr = data.stdev / np.sqrt(data.dur - data.rej)
    plot_error(stderr * 1000, ax=error)
    plot_temperature(data.in_temp, data.get("out_temp"), ax=temp)
    plot_tilts(data.tilt_x, data.tilt_y, ax=tilts)
    plot_drift(fit, ax=drift)
    for _, group in selected.groupby("setup"):
        autocorrelation_plot(group.g_result, ax=correlation, color="k")

    plot_truncate(selected.setup, fig.axes)
    for ax in fig.axes:
        ax.xaxis.set_major_formatter(dates.DateFormatter("%H:%M"))
        ax.set_xlim(dates.date2num(data.index.min()), dates.date2num(data.index.max()))

    fig.tight_layout()
    return fig
