"""Turn a sweep's results directory into a summary table and charts.

    python -m analysis.plot results/phase1

Writes into <results>/report/: summary.csv, summary.md, and PNG charts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# ---------------------------------------------------------------- style (light theme)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
# Fixed order, so a workload keeps the same color in every chart.
WORKLOAD_ORDER = ["reasoning", "balanced", "prefill-heavy", "real"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.labelsize": 9, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False, "legend.fontsize": 8,
    "font.size": 9,
})

METRICS = ["ttft", "tpot", "itl", "e2el"]
STATS = ["mean", "median", "p50", "p90", "p99"]


# ---------------------------------------------------------------- loading

def load_rows(root: Path) -> pd.DataFrame:
    rows = []
    for meta_path in sorted(root.rglob("*.meta.json")):
        meta = json.loads(meta_path.read_text())
        if meta.get("status") != "ok":
            continue
        res_path = meta_path.with_name(meta_path.name.replace(".meta.json", ".json"))
        if not res_path.exists():
            continue
        res = json.loads(res_path.read_text())
        row = {k: meta.get(k) for k in ("server", "experiment", "workload", "concurrency",
                                         "request_rate", "repeat", "num_prompts", "run_id")}
        for k in ("completed", "duration", "total_input_tokens", "total_output_tokens",
                  "request_throughput", "output_throughput", "total_token_throughput",
                  "request_goodput"):
            row[k] = res.get(k)
        for m in METRICS:
            for s in STATS:
                key = f"{s}_{m}_ms"
                if key in res:
                    row[key] = res[key]
        if row.get("completed"):
            row["mean_output_len"] = (row.get("total_output_tokens") or 0) / row["completed"]
        sm = meta.get("server_metrics") or {}
        row["kv_cache_max"] = sm.get("kv_cache_usage_perc_max", sm.get("gpu_cache_usage_perc_max"))
        row["running_max"] = sm.get("num_requests_running_max")
        row["waiting_max"] = sm.get("num_requests_waiting_max")
        row["preemptions"] = sm.get("num_preemptions_total_delta")
        row["prefix_hit_rate"] = sm.get("prefix_cache_hit_rate")
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Some vLLM versions report p50 only as "median"; make p50 always exist.
    for m in METRICS:
        if f"p50_{m}_ms" not in df and f"median_{m}_ms" in df:
            df[f"p50_{m}_ms"] = df[f"median_{m}_ms"]
    return df


def color_map(names) -> dict[str, str]:
    ordered = [n for n in WORKLOAD_ORDER if n in names] + sorted(n for n in names if n not in WORKLOAD_ORDER)
    return {n: SERIES[i % len(SERIES)] for i, n in enumerate(ordered)}


def col(df: pd.DataFrame, name: str) -> pd.Series:
    return df[name] if name in df else pd.Series([float("nan")] * len(df), index=df.index)


# ---------------------------------------------------------------- charts

def _log2_x(ax, values):
    ax.set_xscale("log", base=2)
    ax.set_xticks(values)
    ax.set_xticklabels([str(int(v)) for v in values])


def _slo(ax, value, label):
    ax.axhline(value, color=MUTED, linestyle="--", linewidth=1)
    ax.annotate(label, xy=(1, value), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                textcoords="offset points", ha="right", fontsize=7, color=MUTED)


def plot_concurrency(df: pd.DataFrame, out: Path, server: str, slo: dict) -> list[Path]:
    d = df[(df.server == server) & df.concurrency.notna() & (df.repeat == 0)
           & df.experiment.str.startswith("concurrency")].copy()
    if d.empty:
        return []
    d = d.sort_values("concurrency")
    workloads = [w for w in color_map(set(d.workload)).keys()]
    colors = color_map(set(d.workload))
    files = []

    # 1) Throughput vs concurrency
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for w in workloads:
        g = d[d.workload == w]
        ax.plot(g.concurrency, g.output_throughput, marker="o", color=colors[w], label=w)
    _log2_x(ax, sorted(d.concurrency.unique()))
    ax.set_xlabel("Concurrency (in-flight requests)")
    ax.set_ylabel("Output tokens / s")
    ax.set_title(f"Output throughput vs concurrency ({server})", loc="left")
    ax.set_ylim(bottom=0)
    ax.legend()
    files.append(_save(fig, out / f"{server}_throughput_vs_concurrency.png"))

    # 2) Latency small multiples: rows = metric, cols = workload; p50 solid, p99 dashed
    rows = [("ttft", "TTFT (ms)"), ("tpot", "TPOT (ms)"), ("e2el", "End-to-end latency (s)")]
    fig, axes = plt.subplots(len(rows), len(workloads), figsize=(3.2 * len(workloads), 7.5),
                             squeeze=False, sharex=True)
    for j, w in enumerate(workloads):
        g = d[d.workload == w]
        for i, (m, label) in enumerate(rows):
            ax = axes[i][j]
            scale = 1000.0 if m == "e2el" else 1.0
            ax.plot(g.concurrency, col(g, f"p50_{m}_ms") / scale, marker="o", color=colors[w], label="p50")
            ax.plot(g.concurrency, col(g, f"p99_{m}_ms") / scale, marker="o", color=colors[w],
                    linestyle="--", alpha=0.7, label="p99")
            if m in slo:
                _slo(ax, slo[m], f"target {slo[m]} ms")
            _log2_x(ax, sorted(d.concurrency.unique()))
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(w, loc="left")
            if j == 0:
                ax.set_ylabel(label)
            if i == len(rows) - 1:
                ax.set_xlabel("Concurrency")
    axes[0][0].legend(loc="upper left")
    fig.suptitle(f"Latency vs concurrency, p50 solid / p99 dashed ({server})", x=0.01, ha="left",
                 color=INK, fontsize=11)
    files.append(_save(fig, out / f"{server}_latency_vs_concurrency.png"))

    # 3) Latency-throughput tradeoff: the classic serving curve
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for w in workloads:
        g = d[d.workload == w]
        ax.plot(g.output_throughput, col(g, "p50_tpot_ms"), marker="o", color=colors[w], label=w)
        for _, r in pd.concat([g.head(1), g.tail(1)]).iterrows():
            ax.annotate(f"c={int(r.concurrency)}", (r.output_throughput, r.p50_tpot_ms),
                        xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK_2)
    if "tpot" in slo:
        _slo(ax, slo["tpot"], f"TPOT target {slo['tpot']} ms")
    ax.set_xlabel("Output tokens / s (system)")
    ax.set_ylabel("TPOT p50 (ms) = per-user slowness")
    ax.set_title(f"Throughput vs per-user latency ({server})", loc="left")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend()
    files.append(_save(fig, out / f"{server}_latency_throughput.png"))

    # 4) Goodput vs throughput (req/s), per workload
    if "request_goodput" in d and d.request_goodput.notna().any():
        fig, axes = plt.subplots(1, len(workloads), figsize=(3.2 * len(workloads), 3.4), squeeze=False)
        for j, w in enumerate(workloads):
            g = d[d.workload == w]
            ax = axes[0][j]
            ax.plot(g.concurrency, g.request_throughput, marker="o", color=colors[w], label="throughput")
            ax.plot(g.concurrency, g.request_goodput, marker="o", color=colors[w], linestyle="--",
                    label="goodput")
            _log2_x(ax, sorted(d.concurrency.unique()))
            ax.set_ylim(bottom=0)
            ax.set_title(w, loc="left")
            ax.set_xlabel("Concurrency")
            if j == 0:
                ax.set_ylabel("Requests / s")
        axes[0][0].legend(loc="upper left")
        fig.suptitle(f"Goodput (requests meeting targets) vs raw throughput ({server})",
                     x=0.01, ha="left", color=INK, fontsize=11)
        files.append(_save(fig, out / f"{server}_goodput.png"))

    # 5) KV cache pressure
    if d.kv_cache_max.notna().any():
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        for w in workloads:
            g = d[d.workload == w]
            ax.plot(g.concurrency, g.kv_cache_max * 100, marker="o", color=colors[w], label=w)
        _log2_x(ax, sorted(d.concurrency.unique()))
        ax.set_ylim(0, 105)
        ax.set_xlabel("Concurrency")
        ax.set_ylabel("Peak KV cache usage (%)")
        ax.set_title(f"KV cache pressure ({server})", loc="left")
        ax.legend()
        files.append(_save(fig, out / f"{server}_kv_cache.png"))
    return files


def plot_rate(df: pd.DataFrame, out: Path, server: str, slo: dict) -> list[Path]:
    d = df[(df.server == server) & df.request_rate.notna() & (df.repeat == 0)].sort_values("request_rate")
    if d.empty:
        return []
    files = []
    colors = color_map(set(d.workload))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, m, label in ((axes[0], "ttft", "TTFT (ms)"), (axes[1], "tpot", "TPOT (ms)")):
        for w, g in d.groupby("workload"):
            ax.plot(g.request_rate, col(g, f"p50_{m}_ms"), marker="o", color=colors[w], label=f"{w} p50")
            ax.plot(g.request_rate, col(g, f"p99_{m}_ms"), marker="o", color=colors[w],
                    linestyle="--", alpha=0.7, label=f"{w} p99")
        if m in slo:
            _slo(ax, slo[m], f"target {slo[m]} ms")
        ax.set_xlabel("Offered load (requests / s, Poisson)")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper left")
    fig.suptitle(f"Latency vs offered load ({server})", x=0.01, ha="left", color=INK, fontsize=11)
    files.append(_save(fig, out / f"{server}_latency_vs_rate.png"))
    return files


def plot_server_comparison(df: pd.DataFrame, out: Path) -> list[Path]:
    """Phase 2/3: when several server configs ran, compare them per workload."""
    d = df[df.concurrency.notna() & (df.repeat == 0) & df.experiment.str.startswith("concurrency")]
    servers = list(dict.fromkeys(d.server))
    if len(servers) < 2:
        return []
    colors = {s: SERIES[i % len(SERIES)] for i, s in enumerate(servers)}
    files = []
    for w, g in d.groupby("workload"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for s in servers:
            gs = g[g.server == s].sort_values("concurrency")
            axes[0].plot(gs.concurrency, gs.output_throughput, marker="o", color=colors[s], label=s)
            axes[1].plot(gs.concurrency, col(gs, "p50_tpot_ms"), marker="o", color=colors[s], label=s)
        for ax, label in ((axes[0], "Output tokens / s"), (axes[1], "TPOT p50 (ms)")):
            _log2_x(ax, sorted(g.concurrency.unique()))
            ax.set_xlabel("Concurrency")
            ax.set_ylabel(label)
            ax.set_ylim(bottom=0)
        axes[0].legend()
        fig.suptitle(f"Server configs compared: {w}", x=0.01, ha="left", color=INK, fontsize=11)
        files.append(_save(fig, out / f"compare_{w}.png"))
    return files


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- tables

def md_table(df: pd.DataFrame, floatfmt: str = "{:.1f}") -> str:
    def fmt(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else floatfmt.format(v)
        return str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def variance_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.experiment == "variance"]
    if d.empty:
        return d
    agg = d.groupby(["server", "workload", "concurrency"]).agg(
        runs=("repeat", "count"),
        tput_mean=("output_throughput", "mean"), tput_std=("output_throughput", "std"),
        tpot_p50_mean=("p50_tpot_ms", "mean"), tpot_p50_std=("p50_tpot_ms", "std"),
        ttft_p99_mean=("p99_ttft_ms", "mean"), ttft_p99_std=("p99_ttft_ms", "std"),
    ).reset_index()
    agg["tput_cv_%"] = 100 * agg.tput_std / agg.tput_mean
    return agg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path, help="results/<sweep> directory")
    ap.add_argument("--ttft-slo", type=float, default=1000)
    ap.add_argument("--tpot-slo", type=float, default=50)
    args = ap.parse_args(argv)

    df = load_rows(args.results)
    if df.empty:
        print(f"no successful runs found under {args.results}")
        return 1
    out = args.results / "report"
    out.mkdir(parents=True, exist_ok=True)
    slo = {"ttft": args.ttft_slo, "tpot": args.tpot_slo}

    df = df.sort_values(["server", "experiment", "workload", "concurrency", "request_rate", "repeat"])
    df.to_csv(out / "summary.csv", index=False)

    files = []
    for server in dict.fromkeys(df.server):
        files += plot_concurrency(df, out, server, slo)
        files += plot_rate(df, out, server, slo)
    files += plot_server_comparison(df, out)

    show = ["server", "experiment", "workload", "concurrency", "request_rate", "repeat", "completed",
            "output_throughput", "request_goodput", "p50_ttft_ms", "p99_ttft_ms", "p50_tpot_ms",
            "p99_tpot_ms", "p50_e2el_ms", "mean_output_len", "kv_cache_max", "preemptions"]
    md = [f"# Results: {args.results.name}", "",
          f"Goodput targets: TTFT < {slo['ttft']:g} ms, TPOT < {slo['tpot']:g} ms", "",
          "## All runs", "", md_table(df[[c for c in show if c in df]])]
    var = variance_table(df)
    if not var.empty:
        md += ["", "## Run-to-run variance", "", md_table(var, "{:.2f}")]
    md += ["", "## Charts", ""] + [f"![{f.stem}]({f.name})" for f in files]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"{len(df)} runs -> {out}")
    for f in files:
        print(f"  {f.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
