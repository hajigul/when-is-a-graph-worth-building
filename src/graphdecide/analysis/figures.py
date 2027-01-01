"""Figures for the report.

Colours come from a validated categorical palette (slots 1-4, fixed order, never
cycled). Several of those hues fall below 3:1 contrast on white, so every chart
carries visible labels and the report repeats each figure as a table.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Fixed slot order. A system always keeps its colour, whatever the chart.
SERIES = {
    "bm25": "#257de0",
    "vector": "#f47230",
    "graph": "#00b894",
    "hybrid": "#f2a600",
}
SERIES["none"] = "#9c9c9c"  # no system reaches the usefulness floor
SYSTEM_ORDER = ["bm25", "vector", "graph", "hybrid"]
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#e5e5e5"

QTYPE_ORDER = [
    "single_hop",
    "two_hop",
    "three_hop",
    "set_list",
    "aggregation_count",
    "comparison",
    "negation",
]


def _style(ax, ylabel: str = "", xlabel: str = "") -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, labelsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_SOFT, fontsize=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_SOFT, fontsize=10)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def answerability_by_qtype(rows: pd.DataFrame, out: Path) -> Path:
    pivot = rows.pivot_table(index="qtype", columns="system", values="answerable")
    pivot = pivot.reindex([q for q in QTYPE_ORDER if q in pivot.index])
    systems = [s for s in SYSTEM_ORDER if s in pivot.columns]

    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(pivot.index))
    width = 0.78 / max(1, len(systems))
    for i, system in enumerate(systems):
        offset = (i - (len(systems) - 1) / 2) * width
        values = pivot[system].to_numpy()
        bars = ax.bar(
            x + offset, values, width * 0.92, label=system, color=SERIES[system],
            edgecolor="white", linewidth=1.0,
        )
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(
                f"{value:.2f}",
                (bar.get_x() + bar.get_width() / 2, value),
                textcoords="offset points", xytext=(0, 2),
                ha="center", fontsize=7, color=INK,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([q.replace("_", " ") for q in pivot.index], fontsize=9, color=INK)
    ax.set_ylim(0, 1.12)
    _style(ax, ylabel="answerability")
    ax.legend(frameon=False, ncol=len(systems), fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, 1.14), labelcolor=INK)
    ax.set_title("Can the answer be derived from what was retrieved?",
                 fontsize=12, color=INK, loc="left", pad=26)
    return _save(fig, out / "answerability_by_qtype.png")


def _line_panel(ax, rows: pd.DataFrame, xcol: str, xlabel: str) -> None:
    pivot = rows.pivot_table(index=xcol, columns="system", values="answerable")
    for system in [s for s in SYSTEM_ORDER if s in pivot.columns]:
        series = pivot[system].dropna()
        ax.plot(series.index, series.to_numpy(), color=SERIES[system], linewidth=2.0,
                marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1.0)
        ax.annotate(
            system,
            (series.index[-1], series.to_numpy()[-1]),
            textcoords="offset points", xytext=(6, 0),
            fontsize=9, color=INK, va="center",
        )
    ax.set_ylim(0, 1.05)
    ax.set_xlim(min(pivot.index), max(pivot.index) + (max(pivot.index) - min(pivot.index)) * 0.22)
    _style(ax, ylabel="answerability", xlabel=xlabel)


def quality_and_dispersion(rows: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    graph_rows = rows.copy()
    graph_rows["precision_bin"] = graph_rows["graph_precision"].round(2)
    _line_panel(axes[0], graph_rows.rename(columns={"precision_bin": "p"}), "p",
                "graph precision")
    axes[0].set_title("As the graph degrades", fontsize=11, color=INK, loc="left")
    _line_panel(axes[1], rows, "dispersion", "evidence dispersion")
    axes[1].set_title("As evidence scatters across passages", fontsize=11, color=INK, loc="left")
    return _save(fig, out / "quality_and_dispersion.png")


def ranking_bottleneck(rows: pd.DataFrame, out: Path) -> Path:
    """Where multi-hop retrieval actually fails.

    Three stages for the graph system: what traversal could reach, what survived
    ranking into the prompt, and what was finally answerable. A tall first bar
    beside a short second one means the facts were found and then discarded,
    which is a ranking problem rather than a reachability one.
    """
    needed = {"graph_fact_reach", "graph_fact_kept"}
    sub = (
        rows[(rows["system"] == "graph") & rows["graph_fact_reach"].notna()]
        if needed <= set(rows.columns)
        else rows.iloc[0:0]
    )
    if sub.empty:
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.text(0.5, 0.5, "no graph-reach measurements in this run", ha="center")
        ax.axis("off")
        return _save(fig, out / "ranking_bottleneck.png")

    stages = [
        ("graph_fact_reach", "reached by traversal", "#257de0"),
        ("graph_fact_kept", "kept after ranking", "#f47230"),
        ("answerable", "answerable", "#00b894"),
    ]
    pivot = sub.pivot_table(index="hops", values=[s[0] for s in stages])
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(len(pivot.index))
    width = 0.74 / len(stages)
    for i, (col, label, colour) in enumerate(stages):
        offset = (i - (len(stages) - 1) / 2) * width
        values = pivot[col].to_numpy()
        bars = ax.bar(x + offset, values, width * 0.9, color=colour, label=label,
                      edgecolor="white", linewidth=1.0)
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, value),
                        textcoords="offset points", xytext=(0, 2), ha="center",
                        fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(h)}-hop questions" for h in pivot.index], fontsize=9, color=INK)
    ax.set_ylim(0, 1.14)
    _style(ax, ylabel="fraction of gold facts")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.13))
    ax.set_title("Multi-hop failure is a ranking problem, not a reach problem",
                 fontsize=11, color=INK, loc="left", pad=22)
    return _save(fig, out / "ranking_bottleneck.png")


def _modal(series: pd.Series):
    """Most common label, tolerating empty bins left by pd.cut."""
    counts = series.value_counts()
    return counts.idxmax() if len(counts) else np.nan


def recommendation_map(table: pd.DataFrame, out: Path) -> Path:
    """Which system the rule picks, over graph quality and question depth."""
    df = table.copy()
    df["precision_bin"] = pd.cut(
        df["graph_precision"], [0, 0.6, 0.75, 0.9, 1.01],
        labels=["<0.60", "0.60-0.75", "0.75-0.90", ">0.90"], include_lowest=True,
    )
    order = [*SYSTEM_ORDER, "none"]
    grid = df.pivot_table(
        index="precision_bin", columns="qtype", values="recommended",
        aggfunc=_modal, observed=False,
    )
    cols = [q for q in QTYPE_ORDER if q in grid.columns]
    grid = grid[cols]

    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    codes = grid.map(lambda v: order.index(v) if isinstance(v, str) and v in order else np.nan)
    ax.imshow(np.zeros_like(codes.to_numpy(dtype=float)), cmap="Greys", vmin=0, vmax=1)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            value = grid.iat[i, j]
            if not isinstance(value, str):
                continue
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=SERIES[value],
                                       edgecolor="white", linewidth=2))
            ax.text(j, i, value, ha="center", va="center", fontsize=9, color="white",
                    fontweight="bold")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c.replace("_", "\n") for c in cols], fontsize=9, color=INK)
    ax.set_yticks(range(grid.shape[0]))
    ax.set_yticklabels(list(grid.index), fontsize=9, color=INK)
    ax.set_ylabel("graph precision", color=INK_SOFT, fontsize=10)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Cheapest system that is not significantly worse than the best",
                 fontsize=12, color=INK, loc="left", pad=12)
    return _save(fig, out / "recommendation_map.png")


def cost_benefit(table: pd.DataFrame, out: Path) -> Path:
    """Gain over vector against the extra context it costs. Three series: the
    all-pairs cap for scatter."""
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for system in ["bm25", "graph", "hybrid"]:
        score_col, token_col = f"score_{system}", f"tokens_{system}"
        if score_col not in table:
            continue
        gain = (table[score_col] - table["score_vector"]) * 100
        extra = table[token_col] - table["tokens_vector"]
        ax.scatter(extra, gain, s=26, color=SERIES[system], alpha=0.75,
                   edgecolor="white", linewidth=0.8, label=system)
    ax.axhline(0, color=INK_SOFT, linewidth=1.0, linestyle="--")
    _style(ax, ylabel="answerability gain over vector (points)",
           xlabel="extra context tokens per query")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    ax.set_title("What the extra machinery buys", fontsize=11, color=INK, loc="left")
    return _save(fig, out / "cost_benefit.png")


def make_all(rows: pd.DataFrame, table: pd.DataFrame, out: Path) -> list[Path]:
    return [
        answerability_by_qtype(rows, out),
        quality_and_dispersion(rows, out),
        ranking_bottleneck(rows, out),
        recommendation_map(table, out),
        cost_benefit(table, out),
    ]
