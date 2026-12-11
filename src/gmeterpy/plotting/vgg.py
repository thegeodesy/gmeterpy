"""Residual diagnostics for vertical gravity fits."""

# Okabe-Ito colours, omitting yellow on white paper.
_PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#222222")
_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "p", "h", "<", ">")


def residual_plot(result, station=None):
    """Four diagnostic views of geodetic level residuals, omitting undefined scores."""
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import probplot

    levels = result.influence_table()
    scores = levels.studentized_residual.to_numpy()
    valid = np.isfinite(scores)
    groups = list(levels.groupby("set_id", sort=False))
    ink = "#142D40"
    accent = "#B44517"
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
                edgecolors=_PALETTE[i % len(_PALETTE)],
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
