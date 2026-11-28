"""Render the LIMIT quality comparison and the IVF latency trade-off."""

from pathlib import Path
from typing import Any


def plot_results(report: dict[str, Any], destination: Path) -> None:
    """Save a two-panel figure using the same report that is written to JSON."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = report["methods"]
    exact, *ivf = methods
    most_probes = ivf[-1]
    cutoffs = list(exact["recall_pct"])
    colors = {"exact": "#145DA0", "ivf": "#C04D1A"}
    fig, (quality, tradeoff) = plt.subplots(1, 2, figsize=(12, 5.4))
    fig.subplots_adjust(
        left=0.08, right=0.95, top=0.77, bottom=0.31, wspace=0.32
    )
    fig.text(
        0.08, 0.94, "Dense retrieval on LIMIT", fontsize=20, weight="bold"
    )
    fig.text(
        0.08,
        0.885,
        f"{report['documents']:,} documents   /   {report['queries']:,} queries"
        f"   /   MiniLM · {report['dimension']} dimensions",
        fontsize=11,
        color="#475569",
    )

    for (name, recalls), color in zip(
        report["paper_recall_pct"].items(),
        ("#4B5563", "#427B5A", "#78678A"),
        strict=True,
    ):
        paper_cutoffs = [k for k in cutoffs if k in recalls]
        if not paper_cutoffs:
            continue
        quality.plot(
            paper_cutoffs,
            [recalls[k] for k in paper_cutoffs],
            "o--",
            color=color,
            lw=1.5,
            ms=4,
            label=f"Paper: {name}",
        )
    quality.plot(
        cutoffs,
        list(exact["recall_pct"].values()),
        "o-",
        color=colors["exact"],
        lw=2,
        label=exact["method"],
    )
    quality.plot(
        cutoffs,
        list(most_probes["recall_pct"].values()),
        "x-",
        color=colors["ivf"],
        lw=1.4,
        label=most_probes["method"],
    )
    quality.set(
        xscale="log",
        ylim=(0, 103),
        xlabel="Retrieval cutoff k",
        ylabel="Recall against qrels (%)",
    )
    quality.set_xticks(cutoffs, labels=[str(k) for k in cutoffs])
    quality.minorticks_off()
    quality.legend(
        loc="upper left",
        bbox_to_anchor=(-0.05, -0.24),
        ncols=2,
        frameon=False,
        fontsize=8.5,
    )

    k = max(cutoffs)
    tradeoff.plot(
        [row["median_ms"] for row in ivf],
        [row["neighbor_recall_pct"][k] for row in ivf],
        "o-",
        color=colors["ivf"],
        lw=2,
    )
    for row in ivf:
        tradeoff.annotate(
            str(row["nprobe"]),
            (row["median_ms"], row["neighbor_recall_pct"][k]),
            xytext=(5, -12),
            textcoords="offset points",
            fontsize=9,
            color=colors["ivf"],
        )
    tradeoff.scatter(exact["median_ms"], 100, color=colors["exact"], zorder=3)
    tradeoff.annotate(
        "Exact",
        (exact["median_ms"], 100),
        xytext=(-5, 8),
        textcoords="offset points",
        ha="right",
        color=colors["exact"],
    )
    tradeoff.set(
        xscale="log",
        ylim=(0, 112),
        xlabel="Median search time (ms, log scale)",
        ylabel=f"Exact top-{k} recovered (%)",
    )
    tradeoff.text(
        0,
        -0.28,
        "Orange labels show the number of IVF clusters searched.",
        transform=tradeoff.transAxes,
        fontsize=8.5,
        color="#475569",
    )
    for axis, title in (
        (quality, "A. Relevance on the full corpus"),
        (tradeoff, "B. IVF speed vs. neighbor recall"),
    ):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#E2E8F0")
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
    fig.text(
        0.08,
        0.045,
        "Paper references: LIMIT, Table 5. Local timings exclude encoding and index build.",
        fontsize=9,
        color="#475569",
    )
    fig.savefig(destination, dpi=180, facecolor="white")
    plt.close(fig)
