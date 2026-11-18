"""Run a benchmark sweep: start each vLLM server config, then run `vllm bench serve` per point.

    python -m bench.run_sweep configs/sweeps/phase1.yaml --dry-run
    python -m bench.run_sweep configs/sweeps/phase1.yaml --smoke
    python -m bench.run_sweep configs/sweeps/phase1.yaml [--only REGEX] [--force]
    python -m bench.run_sweep configs/sweeps/phase1.yaml --server-url http://127.0.0.1:8000

Results go to results/<sweep>/<server>/<experiment>/<run_id>.{json,meta.json,metrics.jsonl,log}.
A point counts as done when its meta.json says status == "ok". Re-running skips done points.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from .config import REPO_ROOT, Point, Sweep, estimate_point_seconds, load_sweep, to_cli_flags
from .metrics import MetricsSampler
from .server import ServerStartError, VLLMServer

RESULTS_ROOT = REPO_ROOT / "results"


# --------------------------------------------------------------------------- bench command

def build_bench_cmd(p: Point, base_url: str, defaults: dict, out_dir: Path | None,
                    filename: str | None) -> list[str]:
    w = p.workload
    chat = bool(w.get("chat", False))
    cmd = [
        "vllm", "bench", "serve",
        "--backend", "openai-chat" if chat else "vllm",
        "--endpoint", "/v1/chat/completions" if chat else "/v1/completions",
        "--base-url", base_url,
        "--model", p.server.model,
        "--dataset-name", w["dataset"],
        "--num-prompts", str(p.num_prompts),
        "--seed", str(p.seed),
        "--percentile-metrics", ",".join(defaults.get("percentile_metrics", ["ttft", "tpot", "itl", "e2el"])),
        "--metric-percentiles", ",".join(str(x) for x in defaults.get("percentiles", [50, 90, 99])),
        "--disable-tqdm",
    ]

    if w["dataset"] == "random":
        cmd += ["--random-input-len", str(w["input_len"]),
                "--random-output-len", str(w["output_len"]),
                "--random-range-ratio", str(w.get("range_ratio", 0.0))]
        if w.get("ignore_eos", True):
            cmd.append("--ignore-eos")
    elif w["dataset"] == "hf":
        cmd += ["--dataset-path", w["dataset_path"]]
        if w.get("hf_split"):
            cmd += ["--hf-split", w["hf_split"]]
        if w.get("output_len"):
            cmd += ["--hf-output-len", str(w["output_len"])]
    else:
        if w.get("dataset_path"):
            cmd += ["--dataset-path", w["dataset_path"]]

    if p.concurrency is not None:
        cmd += ["--max-concurrency", str(p.concurrency), "--request-rate", "inf"]
    else:
        cmd += ["--request-rate", str(p.request_rate), "--burstiness", "1.0"]

    goodput = defaults.get("goodput")
    if goodput:
        cmd += ["--goodput", *(f"{k}:{v}" for k, v in goodput.items())]

    if out_dir is not None:
        cmd += ["--save-result", "--result-dir", str(out_dir), "--result-filename", filename]
        if defaults.get("save_detailed"):
            cmd.append("--save-detailed")

    cmd += to_cli_flags(w.get("bench_args") or {})
    return cmd


def warmup_point(server_cfg, defaults: dict) -> Point | None:
    wu = defaults.get("server_warmup")
    if not wu:
        return None
    workload = {"dataset": "random", "input_len": wu["input_len"], "output_len": wu["output_len"]}
    return Point(server_cfg, "warmup", "warmup", workload, int(wu["num_prompts"]), 0,
                 concurrency=int(wu["concurrency"]))


# --------------------------------------------------------------------------- bookkeeping

def point_paths(root: Path, p: Point) -> dict[str, Path]:
    d = root / p.server.name / p.experiment
    return {"dir": d, "result": d / f"{p.run_id}.json", "meta": d / f"{p.run_id}.meta.json",
            "metrics": d / f"{p.run_id}.metrics.jsonl", "log": d / f"{p.run_id}.log"}


def is_done(root: Path, p: Point) -> bool:
    paths = point_paths(root, p)
    if not (paths["meta"].exists() and paths["result"].exists()):
        return False
    try:
        return json.loads(paths["meta"].read_text()).get("status") == "ok"
    except (OSError, json.JSONDecodeError):
        return False


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def collect_env(root: Path) -> None:
    """Snapshot software and GPU info once per sweep directory."""
    info: dict = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                  "python": sys.version}
    probe = ("import json, torch, vllm, transformers; print(json.dumps({"
             "'vllm': vllm.__version__, 'torch': torch.__version__, 'cuda': torch.version.cuda,"
             "'transformers': transformers.__version__,"
             "'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))")
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    info["versions"] = json.loads(r.stdout) if r.returncode == 0 else {"error": r.stderr[-2000:]}
    if shutil.which("nvidia-smi"):
        info["nvidia_smi_L"] = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                                              text=True).stdout
        q = subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True).stdout
        (root / "nvidia-smi-q.txt").write_text(q)
    write_json(root / "env.json", info)


# --------------------------------------------------------------------------- running

def run_bench(cmd: list[str], log_path: Path, timeout_s: float) -> tuple[int, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n\n")
        log.flush()
        try:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            log.write(f"\n[run_sweep] TIMEOUT after {timeout_s:.0f}s\n")
            rc = -999
    return rc, time.monotonic() - t0


def run_point(server: VLLMServer, root: Path, sweep: Sweep, p: Point) -> str:
    paths = point_paths(root, p)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    paths["result"].unlink(missing_ok=True)

    cache_reset = server.reset_prefix_cache()
    cmd = build_bench_cmd(p, server.base_url, sweep.defaults, paths["dir"], paths["result"].name)
    est = estimate_point_seconds(p, sweep.estimate)
    timeout_s = max(1800.0, 4 * est)

    sampler = MetricsSampler(server.base_url, paths["metrics"])
    sampler.start()
    started = datetime.now().isoformat(timespec="seconds")
    rc, wall_s = run_bench(cmd, paths["log"], timeout_s)
    server_metrics = sampler.stop()

    status = "ok" if rc == 0 and paths["result"].exists() else "failed"
    notes = []
    if status == "ok":
        res = json.loads(paths["result"].read_text())
        completed = res.get("completed")
        if completed is not None and completed < p.num_prompts:
            notes.append(f"only {completed}/{p.num_prompts} requests completed")
        if not res.get("total_output_tokens"):
            notes.append("zero output tokens counted; check backend/reasoning parsing")
    if not server.is_alive():
        status = "failed"
        notes.append("server died during run")

    write_json(paths["meta"], {
        **p.describe(), "status": status, "returncode": rc, "notes": notes,
        "started": started, "wall_s": round(wall_s, 1), "estimate_s": round(est, 1),
        "prefix_cache_reset": cache_reset, "server_metrics": server_metrics,
        "server_config": p.server.to_dict(), "bench_cmd": cmd,
    })
    return status


def print_plan(sweep: Sweep, root: Path, todo: list[Point], all_points: list[Point]) -> float:
    print(f"\nSweep {sweep.name!r} -> {root}")
    print(f"{len(all_points)} points, {len(all_points) - len(todo)} done, {len(todo)} to run\n")
    print(f"{'server':<18} {'run_id':<46} {'prompts':>7} {'est':>7}")
    total = 0.0
    servers_needed = []
    for p in todo:
        est = estimate_point_seconds(p, sweep.estimate)
        total += est
        if p.server.name not in servers_needed:
            servers_needed.append(p.server.name)
        print(f"{p.server.name:<18} {p.run_id:<46} {p.num_prompts:>7} {est / 60:>6.1f}m")
    total += len(servers_needed) * float(sweep.estimate.get("server_start_s", 240))
    print(f"\nEstimated total: {total / 3600:.2f} h ({len(servers_needed)} server start(s) included). "
          "Rough; calibrate `estimate:` after the first real runs.\n")
    return total


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep", help="path to sweep YAML")
    ap.add_argument("--smoke", action="store_true", help="tiny version of every experiment")
    ap.add_argument("--dry-run", action="store_true", help="print plan and estimate, run nothing")
    ap.add_argument("--only", help="regex; only run points whose '<server>/<run_id>' matches")
    ap.add_argument("--force", action="store_true", help="re-run points that are already done")
    ap.add_argument("--server-url", help="use an already-running server instead of launching one")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_ROOT)
    args = ap.parse_args(argv)

    sweep = load_sweep(args.sweep, smoke=args.smoke)
    root = args.results_dir / sweep.name
    points = sweep.points
    if args.only:
        rx = re.compile(args.only)
        points = [p for p in points if rx.search(f"{p.server.name}/{p.run_id}")]
    todo = [p for p in points if args.force or not is_done(root, p)]

    print_plan(sweep, root, todo, points)
    if args.dry_run or not todo:
        return 0
    if args.server_url and len({p.server.name for p in todo}) > 1:
        ap.error("--server-url only works when the remaining points use a single server config")

    root.mkdir(parents=True, exist_ok=True)
    collect_env(root)

    failures = 0
    for server_cfg in sweep.servers:
        pts = [p for p in todo if p.server.name == server_cfg.name]
        if not pts:
            continue
        server_dir = root / server_cfg.name
        write_json(server_dir / "server_config.json", server_cfg.to_dict())
        server = VLLMServer(server_cfg, server_dir / "server.log", external_url=args.server_url)
        try:
            server.start()
        except ServerStartError as e:
            print(f"[sweep] server {server_cfg.name} failed to start:\n{e}")
            failures += len(pts)
            continue
        try:
            if server.startup_s is not None:
                write_json(server_dir / "startup.json", {"startup_s": round(server.startup_s, 1)})
            wu = warmup_point(server_cfg, sweep.defaults)
            if wu is not None:
                print("[sweep] server warmup run")
                rc, _ = run_bench(build_bench_cmd(wu, server.base_url, sweep.defaults, None, None),
                                  server_dir / "warmup.log", 900)
                if rc != 0:
                    print(f"[sweep] WARNING: warmup exited {rc}; see {server_dir / 'warmup.log'}")

            for i, p in enumerate(pts, 1):
                if not server.is_alive():
                    print("[sweep] server died, restarting once")
                    server.stop()
                    server.start()
                print(f"[sweep] ({i}/{len(pts)}) {server_cfg.name}/{p.run_id} "
                      f"n={p.num_prompts} ~{estimate_point_seconds(p, sweep.estimate) / 60:.1f}m")
                status = run_point(server, root, sweep, p)
                print(f"[sweep]   -> {status}")
                failures += status != "ok"
        except ServerStartError as e:
            print(f"[sweep] server restart failed, skipping the rest of {server_cfg.name}:\n{e}")
            failures += 1
        finally:
            server.stop()

    print(f"\n[sweep] finished with {failures} failure(s). Results: {root}")
    print(f"[sweep] analyze with: python -m analysis.plot {root}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
