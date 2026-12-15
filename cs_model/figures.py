"""Charts for the report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"


def _style(ax, title, grid="y"):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def predicted_vs_actual(pred, path):
    clients = sorted(pred.client.unique())
    fig, axes = plt.subplots(len(clients), 1, figsize=(9, 2.5 * len(clients)), sharex=True, sharey=True)
    months = sorted(pred.month.unique())
    for ax, client in zip(axes, clients):
        g = pred[pred.client == client].set_index("month")
        g = g.reindex(range_months(months))  # a month without data leaves a gap
        x = g.index.to_timestamp()
        ax.fill_between(x, g.lo.astype(float), g.hi.astype(float), color=ORANGE, alpha=0.12, linewidth=0,
                        label="90% interval")
        ax.plot(x, g.pred, color=ORANGE, linewidth=2, marker="o", markersize=4, label="Predicted by Ridge")
        ax.plot(x, g.cs, color=BLUE, linewidth=2, marker="o", markersize=4, label="Actual")
        _style(ax, client)
        ax.set_ylabel("Cs", color=MUTED, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=8, labelcolor=MUTED)
    fig.suptitle("Cs predicted from earlier months only", x=0.07, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    _save(fig, path)


def range_months(months):
    import pandas as pd
    return pd.period_range(months[0], months[-1], freq="M")


def coefficients(coef, path):
    coef = coef.sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(coef.index, coef, height=0.55, color=BLUE)
    ax.axvline(0, color=AXIS, linewidth=1)
    pad = coef.abs().max() * 0.03
    for i, v in enumerate(coef):
        ax.text(v + (pad if v >= 0 else -pad), i, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=8, color=MUTED)
    ax.margins(x=0.15)
    _style(ax, "Change in predicted Cs for a typical change of each element within a client (one standard deviation)", grid="x")
    _save(fig, path)


def responses(panels, path):
    """panels: list of (title, x, y, xlabel). Only observed months are drawn."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))
    for ax, (title, x, y, xlabel) in zip(axes, panels):
        ax.scatter(x, y, s=36, color=BLUE, edgecolor="white", linewidth=1)
        _style(ax, title)
        ax.set_xlabel(xlabel, color=MUTED, fontsize=8)
        ax.set_ylabel("Cs, difference from the client's yearly mean", color=MUTED, fontsize=8)
    fig.tight_layout()
    _save(fig, path)
