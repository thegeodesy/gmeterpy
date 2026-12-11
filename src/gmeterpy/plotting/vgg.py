"""Print layouts for the vertical gravity fit."""

from math import ceil

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Okabe-Ito colours, omitting yellow on white paper.
_PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#222222")
_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "p", "h", "<", ">")


def style_fit(
    ax,
    *,
    style,
    set_lines,
    highlighted_ids,
    label_sets,
    band,
    curve,
    extrapolation,
    reference,
    h_ref,
    observed_range,
    title,
    degree,
    gradient,
):
    """Style existing artists without recalculating or resampling the model."""
    fig = ax.figure
    mono = style == "monochrome"
    ink = "#202020" if mono else "#142D40"
    accent = "#555555" if mono else "#235E79"
    shade = "#C8C8C8" if mono else "#B6D9E8"
    columns = ceil(len(set_lines) / 18) if label_sets else 0
    legend_width = columns * (0.62 + 0.085 * max(len(key) for key, _ in set_lines))
    width = 6.5 + legend_width
    fig.set_size_inches(width, 7.4)
    fig.subplots_adjust(left=0.82 / width, right=6.18 / width, top=0.86, bottom=0.17)
    ax.set_axisbelow(True)
    ax.grid(color="#E6E6E6", linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#999999")
    ax.tick_params(labelsize=9, colors=ink, length=3)
    ax.set_xlabel("Detrended gravity (µGal)", fontsize=11, color=ink, labelpad=8)
    ax.set_ylabel("Height (m)", fontsize=11, color=ink, labelpad=6)
    fig.text(
        0.82 / width,
        0.945,
        title or "Vertical gravity fit",
        fontsize=15,
        weight="bold",
        color=ink,
        va="top",
        parse_math=False,
    )
    fig.text(
        0.82 / width,
        0.9,
        f"Degree {degree}   |   Removed gradient {gradient:.1f} µGal/m   |   Reference {h_ref:.3f} m",
        fontsize=9,
        color=accent,
        va="top",
    )

    for i, (key, line) in enumerate(set_lines):
        muted = bool(highlighted_ids) and key not in highlighted_ids
        color = (
            "#888888" if muted else ("#444444" if mono else _PALETTE[i % len(_PALETTE)])
        )
        marker = _MARKERS[i % len(_MARKERS)]
        line.set(
            color=color,
            marker=marker,
            markersize=6.5,
            markeredgewidth=1.1,
            markerfacecolor="white" if (i // len(_MARKERS)) % 2 == 0 else color,
            linestyle=(0, (3, 2)),
            linewidth=1.4 if key in highlighted_ids else 0.9,
            alpha=0.3 if muted else 1,
            zorder=4 if not muted else 2,
        )
    band.set(facecolor=shade, edgecolor="none", alpha=0.65, zorder=1)
    keys = []
    if curve is not None:
        curve.set(color=ink, linewidth=2, zorder=3)
        keys.append(Line2D([], [], color=ink, linewidth=2, label="Fit"))
    if extrapolation is not None:
        extrapolation.set(color=ink, linestyle=(0, (4, 2)), linewidth=1.5, zorder=3)
        keys.append(Line2D([], [], color=ink, linestyle="--", label="Extrapolated fit"))
        ymin, ymax = ax.get_ylim()
        for low, high in [
            (ymin, min(ymax, observed_range[0])),
            (max(ymin, observed_range[1]), ymax),
        ]:
            if high > low:
                ax.axhspan(low, high, color="#F1F1F1", zorder=0)
    keys.append(Patch(facecolor=shade, label="±1 standard uncertainty"))
    if reference is not None:
        reference.set(color=accent, linewidth=1.1, linestyle=":")
        ax.annotate(
            f"Ref. {h_ref:.3f} m",
            xy=(0.985, h_ref),
            xycoords=("axes fraction", "data"),
            xytext=(0, -4 if h_ref > sum(ax.get_ylim()) / 2 else 4),
            textcoords="offset points",
            va="top" if h_ref > sum(ax.get_ylim()) / 2 else "bottom",
            ha="right",
            color=accent,
            fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1),
        )
    fig.legend(
        handles=keys,
        loc="lower center",
        bbox_to_anchor=(3.5 / width, 0.026),
        ncols=len(keys),
        frameon=False,
        fontsize=9,
        columnspacing=1.4,
    )
    if label_sets:
        labels, handles = zip(*set_lines, strict=True)
        legend = ax.legend(
            handles,
            labels,
            title="Set ID",
            loc="upper left",
            bbox_to_anchor=(1.03, 1),
            borderaxespad=0,
            ncols=columns,
            frameon=False,
            fontsize=9,
            title_fontsize=10,
            handlelength=1.6,
            handletextpad=0.5,
            columnspacing=1.0,
        )
        for text in legend.get_texts():
            text.set_parse_math(False)
            if text.get_text() in highlighted_ids:
                text.set_fontweight("bold")


def residual_plot(result, station=None, style="standard"):
    """Four diagnostic views of geodetic level residuals, omitting undefined scores."""
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import probplot

    levels = result.influence_table()
    scores = levels.studentized_residual.to_numpy()
    valid = np.isfinite(scores)
    groups = list(levels.groupby("set_id", sort=False))
    mono = style == "monochrome"
    ink = "#222222" if mono else "#142D40"
    accent = "#555555" if mono else "#B44517"
    fig, axes = plt.subplots(
        2, 2, figsize=(10, max(7, 5 + 0.33 * len(groups))), layout="constrained"
    )
    try:
        height, by_set, standard, qq = axes.flat
        title = f"{station}  |  " if station else ""
        fig.suptitle(
            title + "Reconstructed level residuals",
            weight="bold",
            color=ink,
            parse_math=False,
        )
        for ax in axes.flat:
            ax.set_axisbelow(True)
            ax.grid(color="#e8e8e8", linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=9)
        for ax in (height, standard):
            ax.axhline(0, color=ink, linewidth=0.8)
            ax.set_xlabel("Height (m)")
        by_set.axvline(0, color=ink, linewidth=0.8)
        for i, (_key, group) in enumerate(groups):
            options = dict(
                marker=_MARKERS[i % len(_MARKERS)],
                s=32,
                facecolors="white",
                edgecolors=ink if mono else _PALETTE[i % len(_PALETTE)],
                linewidths=1.25,
            )
            height.scatter(group.h, group.resid, **options)
            by_set.scatter(group.resid, np.full(len(group), i), **options)
            standard.scatter(group.h, group.studentized_residual, **options)
        by_set.set_yticks(
            range(len(groups)), [str(key) for key, _ in groups], parse_math=False
        )
        by_set.invert_yaxis()
        height.set_title("Residuals by height", loc="left")
        height.set_ylabel("Fitted - observed (µGal)")
        by_set.set_title("Residuals by set", loc="left")
        by_set.set_xlabel("Fitted - observed (µGal)")
        standard.set_title("Standardized residuals", loc="left")
        standard.set_ylabel("Standardized residual")
        qq.set_title("Normal Q-Q", loc="left")
        qq.set_xlabel("Theoretical normal quantile")
        qq.set_ylabel("Ordered standardized residual")
        if valid.sum() >= 2:
            x, y = probplot(scores[valid], fit=False)
            qq.plot(x, x, color=accent, linestyle="--", linewidth=1)
            qq.scatter(x, y, s=25, color=ink)
        else:
            qq.text(
                0.5,
                0.5,
                "Too few defined residuals",
                ha="center",
                transform=qq.transAxes,
            )
        if not valid.all():
            standard.text(
                0.02,
                0.96,
                f"{(~valid).sum()} undefined",
                va="top",
                transform=standard.transAxes,
            )
        return fig
    except Exception:
        plt.close(fig)
        raise
