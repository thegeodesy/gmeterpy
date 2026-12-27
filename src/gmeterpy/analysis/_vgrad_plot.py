"""Observation and uncertainty panel for a floating vertical profile."""

import itertools

import numpy as np
from matplotlib.figure import Figure

from gmeterpy.models.vgrad import polynomial_vgg_correction_uncertainty


def plot_profile(fit, station, h_ref, ax):
    gp = fit.polynomial
    df = fit.observations.assign(resid=fit.results.resid)
    start = df.h.min()
    slope = (gp(start) - gp(1.0)) / (start - 1.0) if start != 1.0 else gp.deriv()(1.0)

    def reduced(height):
        return gp(height) - slope * height

    own_figure = ax is None
    if own_figure:
        ax = Figure(figsize=(6, 7)).subplots()

    markers = itertools.cycle(("*", "s", "^", "p", "o", "D"))
    colors = itertools.cycle(("g", "r", "m", "c", "y"))

    # plot ties
    for _eqn, group in df.groupby("ci"):
        ga = reduced(group.h) + group.resid
        color = next(colors)
        ax.plot(
            ga,
            group.h,
            "--",
            marker=next(markers),
            color=color,
            markersize=10,
            alpha=0.8,
            linewidth=1.0,
        )

    ax.set_ylabel("Height (m)", fontsize=12)
    ax.set_xlabel(r"Gravity ($\mu Gal$)", fontsize=12)
    ax.set_xlim((-10, 10))
    ax.set_ylim((0, 1.4))

    height = np.linspace(0.0001, 1.4, 100)
    curve = reduced(height)
    n_offsets = df.ci.nunique()
    covariance = fit.results.cov_params().iloc[n_offsets:, n_offsets:]
    std = polynomial_vgg_correction_uncertainty(height, h_ref, covariance)
    ax.plot(curve, height, "b-", linewidth=2.0)
    ax.plot(curve - std, height, "b--", curve + std, height, "b--")
    ax.fill_betweenx(height, curve - std, curve + std, alpha=0.05, color="0.05")
    title = rf"degree={len(covariance)}, ${slope:.1f}\,\mu$Gal / m subtracted, $u_{{k = 1}}$"
    if station:
        if own_figure:
            ax.figure.suptitle(station, fontsize=14, y=0.95)
        else:
            title = f"{station}\n{title}"
    ax.set_title(title, fontsize=12)
    return ax
