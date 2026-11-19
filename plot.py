"""Turn benchmark results into charts and a summary table.

    python plot.py                                  # every label in results/
    python plot.py --name phase2 bf16 awq           # compare BF16 vs AWQ
    python plot.py --name phase3 awq awq-mem95 awq-seqs16 awq-mbt8k awq-kvfp8

Writes to plots/<name>/:
    sharegpt.png, prefix.png   4 panels (throughput and latency vs concurrency), one line per label
    kv_cache.png               KV cache size per label (read from results/<label>/server.log)
    summary.csv                every number in the charts
"""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files; there's no screen on the GPU box
import matplotlib.pyplot as plt

RESULTS = Path("results")
DATASETS = {"sharegpt": "ShareGPT", "prefix": "Prefix Repetition"}

# (title, key in the vllm bench serve JSON, y-axis label, latency target or None)
PANELS = [
    ("Total token throughput", "total_token_throughput", "tokens/s", None),
    ("Output token throughput", "output_throughput", "tokens/s", None),
    ("Mean time to first token (TTFT)", "mean_ttft_ms", "ms", 1000),  # target: TTFT < 1 s
    ("Mean inter-token latency (ITL)", "mean_itl_ms", "ms", 50),      # target: < 50 ms per token
]

# One fixed color per line, in this order (colorblind-checked categorical palette).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load_results(label: str, dataset: str) -> dict[int, dict]:
    """{concurrency: result json} for one label and dataset."""
    out = {}
    for path in (RESULTS / label).glob(f"{dataset}_c*.json"):
        concurrency = int(path.stem.split("_c")[1])
        out[concurrency] = json.loads(path.read_text())
    return dict(sorted(out.items()))


def kv_cache_tokens(label: str) -> int | None:
    """vLLM logs a line like 'GPU KV cache size: 72,064 tokens' at startup."""
    log = RESULTS / label / "server.log"
    if not log.exists():
        return None
    match = re.search(r"GPU KV cache size: ([\d,]+) tokens", log.read_text(errors="replace"))
    return int(match.group(1).replace(",", "")) if match else None


def style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


def plot_dataset(labels: list[str], dataset: str, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    all_levels = set()
    for (title, key, ylabel, target), ax in zip(PANELS, axes.flat):
        for label, color in zip(labels, COLORS):
            results = load_results(label, dataset)
            if not results:
                continue
            levels = list(results)
            all_levels.update(levels)
            ax.plot(levels, [results[c][key] for c in levels], color=color, linewidth=2,
                    marker="o", markersize=7, label=label)
        if target:
            ax.axhline(target, color=MUTED, linestyle="--", linewidth=1)
            ax.annotate(f"target {target} ms", xy=(0.01, target), xycoords=("axes fraction", "data"),
                        xytext=(0, 4), textcoords="offset points", fontsize=9, color=MUTED)
        ax.set_xscale("log", base=2)  # 1, 16, 64 spread evenly
        ax.set_ylim(bottom=0)
        style(ax, title, ylabel)

    for ax in axes.flat:
        ax.set_xticks(sorted(all_levels), [str(c) for c in sorted(all_levels)])
        ax.minorticks_off()
    for ax in axes[1]:
        ax.set_xlabel("concurrency (requests in flight)", color=MUTED)

    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(names), frameon=False)
    fig.suptitle(f"{DATASETS[dataset]}: Qwen3.5-4B on A100 MIG 3g.20gb", y=0.995, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / f"{dataset}.png", dpi=130)
    plt.close(fig)


def plot_kv_cache(labels: list[str], out_dir: Path) -> None:
    sizes = {label: kv_cache_tokens(label) for label in labels}
    sizes = {label: size for label, size in sizes.items() if size}
    if not sizes:
        print("No 'GPU KV cache size' line found in any server.log, skipping kv_cache.png")
        return
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(sizes) + 1.5))
    names = list(sizes)[::-1]  # first label at the top
    bars = ax.barh(names, [sizes[n] for n in names], color=COLORS[0], height=0.6)
    ax.bar_label(bars, labels=[f"{sizes[n]:,}" for n in names], padding=4, color=INK, fontsize=9)
    style(ax, "KV cache capacity (tokens)", "")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)
    fig.tight_layout()
    fig.savefig(out_dir / "kv_cache.png", dpi=130)
    plt.close(fig)


def write_summary(labels: list[str], out_dir: Path) -> None:
    columns = ["label", "dataset", "concurrency", "total_token_throughput", "output_throughput",
               "mean_ttft_ms", "p99_ttft_ms", "mean_itl_ms", "p99_itl_ms", "completed"]
    rows = []
    for label in labels:
        for dataset in DATASETS:
            for concurrency, r in load_results(label, dataset).items():
                rows.append([label, dataset, concurrency] + [round(r.get(k, 0), 1) for k in columns[3:]])

    with open(out_dir / "summary.csv", "w", newline="") as f:
        csv.writer(f).writerows([columns] + rows)

    # Same table on screen, lined up in columns.
    header = ["label", "dataset", "conc", "total tok/s", "out tok/s",
              "TTFT ms", "TTFT p99", "ITL ms", "ITL p99", "done"]
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    for row in [header] + rows:
        print("  ".join(str(x).rjust(w) for x, w in zip(row, widths)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", nargs="*", help="labels to compare (default: all except smoke)")
    parser.add_argument("--name", default="all", help="output folder name under plots/")
    args = parser.parse_args()

    labels = args.labels or sorted(p.name for p in RESULTS.iterdir()
                                   if p.is_dir() and p.name != "smoke")
    if len(labels) > len(COLORS):
        raise SystemExit(f"At most {len(COLORS)} labels per chart; pick fewer.")
    out_dir = Path("plots") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    for dataset in DATASETS:
        plot_dataset(labels, dataset, out_dir)
    plot_kv_cache(labels, out_dir)
    write_summary(labels, out_dir)
    print(f"\nCharts and summary.csv written to {out_dir}/")


if __name__ == "__main__":
    main()
