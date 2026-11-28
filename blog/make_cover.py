"""Cover image for the blog post and README (1600 x 900 px), drawn from the real results.

    python blog/make_cover.py      # run from the repo root -> blog/images/cover.png
"""
import json

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

LEVELS = [1, 8, 16, 32, 64, 96, 128]
# Dark-mode steps of the same palette as the charts (validated on this background).
MODELS = [("bf16-v1", "BF16", "#338ced"), ("awq", "AWQ  W4A16", "#e76624"), ("w8a8", "W8A8  INT8", "#00a888")]
BG_TOP, BG_BOTTOM = "#0a1120", "#13213f"
WHITE, SOFT, DIM, LINE = "#f2f5fb", "#a9b6d0", "#6f7d99", "#24334f"
FONT = "DejaVu Sans"


def background(fig):
    ax = fig.add_axes((0, 0, 1, 1), zorder=-10)
    ax.axis("off")
    # Diagonal gradient + a soft glow behind the chart.
    y, x = np.mgrid[0:1:450j, 0:1:800j]
    t = np.clip(0.65 * y + 0.35 * x, 0, 1)
    top, bottom = (np.array(matplotlib.colors.to_rgb(c)) for c in (BG_TOP, BG_BOTTOM))
    img = top * (1 - t[..., None]) + bottom * t[..., None]
    glow = np.exp(-(((x - 0.76) / 0.25) ** 2 + ((y - 0.48) / 0.32) ** 2))[..., None]
    img = img + glow * np.array([0.02, 0.07, 0.09])
    ax.imshow(np.clip(img, 0, 1), extent=(0, 1, 0, 1), origin="upper", aspect="auto")
    # Faint dot grid.
    gx, gy = np.meshgrid(np.linspace(0.02, 0.98, 49), np.linspace(0.04, 0.96, 24))
    ax.scatter(gx, gy, s=1.2, color="#2a3a5c", alpha=0.5, linewidths=0)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)


def text(fig, x, y, s, size, color=WHITE, weight="normal", **kw):
    fig.text(x, y, s, fontsize=size, color=color, fontweight=weight, family=FONT, **kw)


def stat_card(fig, x, y, w, h, value, caption, color):
    ax = fig.add_axes((x, y, w, h))
    ax.axis("off")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.96, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor="#ffffff", alpha=0.045, edgecolor=LINE, linewidth=1.2))
    ax.add_patch(FancyBboxPatch((0.07, 0.80), 0.16, 0.05, boxstyle="round,pad=0,rounding_size=0.02",
                                facecolor=color, edgecolor="none"))
    ax.text(0.07, 0.50, value, fontsize=24, fontweight="bold", color=WHITE, family=FONT, va="center")
    ax.text(0.07, 0.20, caption, fontsize=11.5, color=SOFT, family=FONT, va="center", linespacing=1.3)


def gpu_strip(fig, x, y, w, h):
    """An A100 as 7 compute slices; our 3g.20gb slice highlighted."""
    ax = fig.add_axes((x, y, w, h))
    ax.axis("off")
    ax.set_xlim(0, 7.6), ax.set_ylim(0, 1)
    # Our slice = 3 of the 7 compute slices, drawn as one block.
    ax.add_patch(FancyBboxPatch((0.05, 0.12), 3 * 1.08 - 0.14, 0.76, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor="#338ced", alpha=0.85, edgecolor="#338ced", linewidth=1.2))
    for i in range(3, 7):
        ax.add_patch(FancyBboxPatch((i * 1.08 + 0.05, 0.12), 0.94, 0.76,
                                    boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor="#ffffff", alpha=0.06, edgecolor=LINE, linewidth=1.2))
    ax.text(1.55, 0.5, "our slice", ha="center", va="center", fontsize=12, color=WHITE, family=FONT,
            fontweight="bold")


def chart(fig):
    ax = fig.add_axes((0.585, 0.24, 0.34, 0.46))
    ax.set_facecolor("none")
    ends = []
    for label, name, color in MODELS:
        tps = [json.load(open(f"results/{label}/sharegpt_c{c}.json"))["output_throughput"] for c in LEVELS]
        for width, alpha in [(10, 0.06), (6, 0.10)]:  # soft glow under each line
            ax.plot(LEVELS, tps, color=color, linewidth=width, alpha=alpha, solid_capstyle="round")
        ax.plot(LEVELS, tps, color=color, linewidth=2.6, solid_capstyle="round")
        ax.scatter(LEVELS, tps, s=36, color=color, edgecolors=BG_BOTTOM, linewidths=1.5, zorder=3)
        ends.append([tps[-1], tps[-1], name, color])
    ends.sort()
    for i in range(1, len(ends)):  # keep the end labels apart
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 190)
    for value, ylab, name, color in ends:
        ax.annotate(name, xy=(128, value), xytext=(128 * 1.18, ylab), textcoords="data", va="center",
                    fontsize=12.5, color=WHITE, family=FONT, fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 8, 16, 32, 64, 128], ["1", "8", "16", "32", "64", "128"])  # 96 has a point, no label
    ax.minorticks_off()
    ax.set_xlim(0.8, 128 * 2.6)
    ax.set_ylim(0, 3000)
    ax.set_yticks([0, 1000, 2000, 3000], ["0", "1k", "2k", "3k"])
    ax.grid(axis="y", color=LINE, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(colors=DIM, labelsize=11, length=0, pad=6)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_family(FONT)
    ax.set_xlabel("concurrent users", color=DIM, fontsize=11.5, family=FONT, labelpad=8)
    text(fig, 0.585, 0.775, "Output tokens/s vs concurrent users", 14, WHITE, "bold")
    text(fig, 0.585, 0.748, "ShareGPT chat traffic · measured", 11.5, DIM)


def main():
    fig = plt.figure(figsize=(16, 9), dpi=100)
    background(fig)

    text(fig, 0.055, 0.875, "L L M   S E R V I N G   B E N C H M A R K", 12.5, "#00a888", "bold")
    text(fig, 0.055, 0.765, "Weight-Only vs.\nWeight-and-Activation\nQuantization", 40, WHITE, "bold",
         va="top", linespacing=1.12)
    text(fig, 0.055, 0.515, "Serving Qwen3-4B with vLLM on one third of an A100", 17.5, SOFT)

    cards = [("2.2×", "AWQ speed-up\nat 1 user", "#e76624"),
             ("+24%", "W8A8 over AWQ\nat 128 users", "#00a888"),
             ("96 vs 64", "users in targets,\nW8A8 vs BF16", "#00a888"),
             ("−0.5 pt", "W8A8 accuracy cost\n(AWQ: −5.5 pt)", "#00a888")]
    for i, (value, caption, color) in enumerate(cards):
        stat_card(fig, 0.055 + i * 0.123, 0.235, 0.113, 0.185, value, caption, color)

    gpu_strip(fig, 0.055, 0.085, 0.235, 0.07)
    text(fig, 0.305, 0.112, "A100 40GB  ·  MIG 3g.20gb  ·  42 SMs  ·  20 GB", 12.5, SOFT, va="center")

    chart(fig)
    text(fig, 0.945, 0.085, "vLLM 0.22  ·  BF16 / AWQ / INT8 W8A8  ·  1–128 users  ·  GSM8K", 11, DIM,
         ha="right", va="center")

    fig.savefig("blog/images/cover.png", dpi=100, facecolor=BG_TOP)
    print("written to blog/images/cover.png")


if __name__ == "__main__":
    main()
