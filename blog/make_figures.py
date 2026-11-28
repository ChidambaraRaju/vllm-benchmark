"""Two extra figures for the blog post (the other charts come from plot.py).

    python blog/make_figures.py      # run from the repo root -> blog/images/

fig_throughput.png  output tokens/s vs users, ShareGPT, BF16 (V1) vs AWQ vs W8A8
fig_burst.png       every request's TTFT vs when it started (W8A8, 64 users): the opening burst
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("blog/images")
# Same colors and styling as plot.py (bf16-v1, awq, w8a8 are its first three series there too).
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MODELS = [("bf16-v1", "BF16", BLUE), ("awq", "AWQ (W4A16)", ORANGE), ("w8a8", "W8A8 (INT8)", GREEN)]
LEVELS = [1, 8, 16, 32, 64, 96, 128]


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


def throughput_figure():
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ends = []
    for label, name, color in MODELS:
        tps = [json.load(open(f"results/{label}/sharegpt_c{c}.json"))["output_throughput"] for c in LEVELS]
        ax.plot(LEVELS, tps, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=name)
        ends.append([tps[-1], tps[-1], name])
    # Direct labels at the line ends (identity never by color alone), pushed apart so they don't overlap.
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 110)
    for value, y, name in ends:
        ax.annotate(f"{name}  {value:,.0f}", xy=(LEVELS[-1], value), xytext=(LEVELS[-1] * 1.12, y),
                    textcoords="data", va="center", fontsize=9, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(LEVELS, [str(c) for c in LEVELS])
    ax.minorticks_off()
    ax.set_xlim(0.8, 450)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("concurrent users (log scale)", color=MUTED)
    style(ax, "Output tokens/s vs concurrent users (ShareGPT)", "tokens/s")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_throughput.png", dpi=150)
    plt.close(fig)


def burst_figure():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, (name, title) in zip(axes, [("sharegpt_c64", "ShareGPT, 64 users"),
                                        ("prefix_c64", "Prefix Repetition, 64 users")]):
        d = json.load(open(f"checks/w8a8-burstcheck/{name}.json"))
        start = np.array(d["start_times"])
        order = np.argsort(start)
        t = start[order] - start.min()
        ttft = np.array(d["ttfts"])[order] * 1000
        burst = np.arange(len(t)) < 64  # the first 64 requests to start
        ax.scatter(t[~burst], ttft[~burst], s=12, color=BLUE, label="steady state", linewidths=0)
        ax.scatter(t[burst], ttft[burst], s=12, color=ORANGE, label="opening burst (first 64)", linewidths=0)
        for value, text in [(np.percentile(ttft, 99), "P99 incl. burst"),
                            (np.percentile(ttft[~burst], 99), "P99 steady state")]:
            ax.axhline(value, color=MUTED, linewidth=1, linestyle="--")
            ax.annotate(f"{text}: {value:,.0f} ms", xy=(t.max(), value), xytext=(0, 4),
                        textcoords="offset points", ha="right", fontsize=9, color=INK)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("request start (seconds into the run)", color=MUTED)
        style(ax, title, "time to first token (ms)")
    axes[0].legend(frameon=False, loc="center right")
    fig.suptitle("Every request's TTFT, W8A8: the slowest 1% are all opening-burst requests",
                 fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig_burst.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    throughput_figure()
    burst_figure()
    print(f"written to {OUT}/")
