"""Turn benchmark results into charts and a summary table.

    python plot.py                                  # every label in results/
    python plot.py --name phase2 bf16 awq           # compare BF16 vs AWQ
    python plot.py --name phase3 awq awq-mem95 awq-seqs16 awq-mbt8k awq-kvfp8

Writes to plots/<name>/:
    sharegpt.png, prefix.png   4 panels (throughput and latency vs concurrency), one line per label
    kv_cache.png               KV cache size per label (read from results/<label>/server.log)
    summary.csv                every number in the charts
    gsm8k.png                  GSM8K accuracy per label (only labels that ran quality.py)
    max_users.csv              highest tested concurrency that still meets the latency targets, + GSM8K

P99 latencies in the charts and in max_users.csv are "steady state": without each run's opening burst
(see add_steady_state). summary.csv has both versions.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
matplotlib.use("Agg")  # draw to files; there's no screen on the GPU box
import matplotlib.pyplot as plt

RESULTS = Path("results")
DATASETS = {"sharegpt": "ShareGPT", "prefix": "Prefix Repetition"}

# Latency targets for a "good" user experience. We judge the P99 (the slowest 1% of requests),
# not the mean, so the targets hold for nearly every user:
#   P99 TTFT < 1 s     -> 99% of users see the first token within a second
#   P99 TPOT < 50 ms   -> 99% of users get text at 20+ tokens/s (faster than reading speed)
# Both are judged in the steady state (see add_steady_state).
TTFT_TARGET_MS = 1000
TPOT_TARGET_MS = 50

# (title, key in the vllm bench serve JSON, y-axis label, latency target or None)
PANELS = [
    ("Total token throughput", "total_token_throughput", "tokens/s", None),
    ("Output token throughput", "output_throughput", "tokens/s", None),
    ("P99 time to first token (TTFT), steady state", "p99_ttft_steady_ms", "ms", TTFT_TARGET_MS),
    ("P99 time per output token (TPOT), steady state", "p99_tpot_steady_ms", "ms", TPOT_TARGET_MS),
]

# One fixed color per line, in this order (colorblind-checked categorical palette).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def add_steady_state(r: dict, concurrency: int, name: str) -> None:
    """Add p99_ttft_steady_ms and p99_tpot_steady_ms to one run's result.

    Every run starts with all <concurrency> requests sent at the same moment, so they queue behind each
    other for their first token. That opening burst is 5-10% of each run's requests, and it decides the
    P99: in a check on w8a8, every request in the P99 tail was a burst request. The steady-state P99
    leaves out the first <concurrency> requests to start. Needs bench.py's per-request data
    (--save-detailed); without it, falls back to the normal P99.
    """
    if "start_times" not in r:
        print(f"WARNING: {name} has no per-request data, using the P99 including the opening burst")
        r["p99_ttft_steady_ms"], r["p99_tpot_steady_ms"] = r["p99_ttft_ms"], r["p99_tpot_ms"]
        return
    steady = np.argsort(r["start_times"])[concurrency:]  # every request except the first <concurrency>
    ttfts = [r["ttfts"][i] * 1000 for i in steady]
    tpots = [np.mean(r["itls"][i]) * 1000 for i in steady if r["itls"][i]]  # average gap between tokens
    r["p99_ttft_steady_ms"] = float(np.percentile(ttfts, 99))
    r["p99_tpot_steady_ms"] = float(np.percentile(tpots, 99))


def load_results(label: str, dataset: str) -> dict[int, dict]:
    """{concurrency: result json} for one label and dataset, with the steady-state P99s added."""
    out = {}
    for path in (RESULTS / label).glob(f"{dataset}_c*.json"):
        concurrency = int(path.stem.split("_c")[1])
        out[concurrency] = json.loads(path.read_text())
        add_steady_state(out[concurrency], concurrency, f"{label}/{path.name}")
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
        ax.set_xscale("log", base=2)  # 1, 8, 16, 32, 64 spread evenly
        ax.set_ylim(bottom=0)
        style(ax, title, ylabel)

    for ax in axes.flat:
        ax.set_xticks(sorted(all_levels), [str(c) for c in sorted(all_levels)])
        ax.minorticks_off()
    for ax in axes[1]:
        ax.set_xlabel("concurrency (requests in flight)", color=MUTED)

    handles, names = axes[0][0].get_legend_handles_labels()
    fig.suptitle(f"{DATASETS[dataset]}: Qwen3-4B-Instruct-2507 on A100 MIG 3g.20gb", y=0.995, fontsize=13)
    # Legend in its own row under the title.
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=len(names), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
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


def gsm8k_accuracy(label: str) -> dict | None:
    """Scores saved by quality.py, or None if this label has no GSM8K check."""
    path = RESULTS / label / "gsm8k.json"
    return json.loads(path.read_text()) if path.exists() else None


def plot_quality(labels: list[str], out_dir: Path) -> None:
    scores = {label: gsm8k_accuracy(label) for label in labels}
    scores = {label: s for label, s in scores.items() if s}
    if not scores:
        return
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(scores) + 1.5))
    names = list(scores)[::-1]  # first label at the top
    acc = [scores[n]["strict_match"] * 100 for n in names]  # see quality.py for why strict-match
    err = [scores[n]["strict_stderr"] * 100 for n in names]
    # Error bar = ±1 standard error. Overlapping bars mean the difference may just be noise.
    bars = ax.barh(names, acc, xerr=err, color=COLORS[0], height=0.6,
                   error_kw={"ecolor": MUTED, "capsize": 4})
    ax.bar_label(bars, labels=[f"{a:.1f}%" for a in acc], padding=14, color=INK, fontsize=9)
    style(ax, "GSM8K accuracy (5-shot, strict-match, %), ± 1 standard error", "")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 100)
    fig.tight_layout()
    fig.savefig(out_dir / "gsm8k.png", dpi=130)
    plt.close(fig)


def write_summary(labels: list[str], out_dir: Path) -> None:
    columns = ["label", "dataset", "concurrency", "total_token_throughput", "output_throughput",
               "mean_ttft_ms", "p99_ttft_ms", "p99_ttft_steady_ms", "mean_tpot_ms", "p99_tpot_ms",
               "p99_tpot_steady_ms", "mean_itl_ms", "p99_itl_ms", "completed"]
    rows = []
    for label in labels:
        for dataset in DATASETS:
            for concurrency, r in load_results(label, dataset).items():
                rows.append([label, dataset, concurrency] + [round(r.get(k, 0), 1) for k in columns[3:]])

    with open(out_dir / "summary.csv", "w", newline="") as f:
        csv.writer(f).writerows([columns] + rows)

    # Same table on screen, lined up in columns.
    header = ["label", "dataset", "conc", "total tok/s", "out tok/s", "TTFT ms", "TTFT p99", "p99 steady",
              "TPOT ms", "TPOT p99", "p99 steady", "ITL ms", "ITL p99", "done"]
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    for row in [header] + rows:
        print("  ".join(str(x).rjust(w) for x, w in zip(row, widths)))


def max_users(label: str, dataset: str) -> tuple[int, float] | None:
    """Highest tested concurrency where the steady-state P99 TTFT and P99 TPOT both meet their targets,
    plus the output tokens/s at that point. None if even concurrency 1 misses a target."""
    best = None
    for concurrency, r in load_results(label, dataset).items():
        if r["p99_ttft_steady_ms"] < TTFT_TARGET_MS and r["p99_tpot_steady_ms"] < TPOT_TARGET_MS:
            best = (concurrency, r["output_throughput"])
    return best


def write_max_users(labels: list[str], out_dir: Path) -> None:
    rows = []
    for label in labels:
        quality = gsm8k_accuracy(label)
        accuracy = f"{quality['strict_match']:.1%}" if quality else "-"
        for dataset in DATASETS:
            if not load_results(label, dataset):
                continue
            best = max_users(label, dataset)
            rows.append([label, dataset, best[0] if best else 0, round(best[1]) if best else 0, accuracy])

    with open(out_dir / "max_users.csv", "w", newline="") as f:
        csv.writer(f).writerows([["label", "dataset", "max_users", "output_tok_s", "gsm8k"]] + rows)

    print(f"\nMax concurrent users within P99 TTFT < {TTFT_TARGET_MS} ms and P99 TPOT < {TPOT_TARGET_MS} ms"
          " (steady state)")
    print("(only the tested levels count, so the true limit is somewhere between this level and the next)")
    header = ["label", "dataset", "max users", "out tok/s there", "GSM8K"]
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
    plot_quality(labels, out_dir)
    write_summary(labels, out_dir)
    write_max_users(labels, out_dir)
    print(f"\nCharts and summary.csv written to {out_dir}/")


if __name__ == "__main__":
    main()
