"""Benchmark the running vLLM server with `vllm bench serve`.

    python bench.py --label bf16 --model Qwen/Qwen3-4B-Instruct-2507          # full run
    python bench.py --label smoke --model Qwen/Qwen3-4B-Instruct-2507 --smoke # quick check (10 prompts)

For every dataset x concurrency level, this saves one result file:
    results/<label>/<dataset>_c<concurrency>.json
If that file already exists, the run is skipped, so re-running after a crash continues
where it stopped. Delete a file to redo that run.

After each run it also saves the server's Prometheus counters (preemptions, prefix cache
queries/hits, KV cache usage, ...) to results/<label>/metrics_<dataset>_c<concurrency>.txt.
The counters add up from server start (warmup included), so one run's numbers = this file
minus the previous run's file. After a restart the counters start again from zero.
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"
METRICS_URL = f"{BASE_URL}/metrics"
SHAREGPT_PATH = "data/ShareGPT_V3_unfiltered_cleaned_split.json"

# How many requests are in flight at once -> how many prompts to send in total.
# More prompts at higher concurrency, so each run lasts long enough to give stable numbers.
# Prefix Repetition needs at least 10 prompts (one per prefix); multiples of 10 give every prefix the same count.
# 96 and 128 were added after the steady-state P99 fix: every setup met the latency targets at 64.
PROMPTS_PER_CONCURRENCY = {1: 50, 8: 160, 16: 320, 32: 480, 64: 640, 96: 960, 128: 1280}

# Dataset-specific flags for `vllm bench serve`.
DATASETS = {
    # Real conversations. Prompt = first user message; output length = length of the original reply.
    "sharegpt": [
        "--dataset-name", "sharegpt",
        "--dataset-path", SHAREGPT_PATH,
    ],
    # Synthetic: 10 shared 512-token prefixes + a unique 256-token suffix per request.
    # Tests prefix caching: after the first request with a prefix, its 512 tokens are reused.
    "prefix": [
        "--dataset-name", "prefix_repetition",
        "--prefix-repetition-prefix-len", "512",
        "--prefix-repetition-suffix-len", "256",
        "--prefix-repetition-num-prefixes", "10",
        "--prefix-repetition-output-len", "256",
    ],
}


def build_command(model: str, dataset: str, concurrency: int, num_prompts: int,
                  out_dir: Path | None, filename: str | None) -> list[str]:
    cmd = [
        "vllm", "bench", "serve",
        "--backend", "vllm",          # /v1/completions: raw prompts, no chat template
        "--base-url", BASE_URL,
        "--model", model,
        "--num-prompts", str(num_prompts),
        "--max-concurrency", str(concurrency),
        "--request-rate", "inf",      # send the next request as soon as a slot is free
        # A different seed per level gives different prompts, so a run can't reuse
        # prefix-cache entries left over from the previous level.
        "--seed", str(concurrency),
        # Always generate the full output length, even if the model would stop earlier.
        # This keeps the amount of work identical between BF16, AWQ and the tuning runs.
        "--ignore-eos",
        # Greedy decoding. vLLM's bench no longer sends temperature 0 by default, so the server would use
        # the model's sampling defaults (0.7, top-k 20, top-p 0.8). Greedy matches older vLLM and the book.
        "--temperature", "0",
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,99",
        *DATASETS[dataset],
    ]
    if out_dir is not None:
        cmd += ["--save-result", "--result-dir", str(out_dir), "--result-filename", filename,
                # Also save every request's start time, TTFT and token gaps. plot.py uses them to leave out
                # the opening burst (all requests start at once) from the P99 latencies.
                "--save-detailed"]
    return cmd


def run(cmd: list[str]) -> None:
    print("\n$", " ".join(cmd), flush=True)
    # Like serve.py: the container's CUDA_VISIBLE_DEVICES=MIG-... crashes vLLM's import, even in the
    # benchmark client. 0 = the one visible device.
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    if subprocess.run(cmd, env=env).returncode != 0:
        sys.exit("vllm bench serve failed (see the output above). Is the server still running?")


def save_metrics(path: Path) -> None:
    """Save a snapshot of the server's /metrics page. A failure only warns: the benchmark
    result itself is already saved."""
    try:
        with urllib.request.urlopen(METRICS_URL, timeout=10) as r:
            path.write_bytes(r.read())
    except OSError as e:
        print(f"WARNING: could not save {path.name}: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, help="results go to results/<label>/")
    parser.add_argument("--model", required=True, help="must match the model the server is running")
    parser.add_argument("--smoke", action="store_true", help="10 prompts at concurrency 1, always re-run")
    args = parser.parse_args()

    out_dir = Path("results") / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = {1: 10} if args.smoke else PROMPTS_PER_CONCURRENCY

    # Warmup: the first requests after startup are slower. This run's results are not saved.
    print("=== warmup ===")
    run(build_command(args.model, "prefix", concurrency=4, num_prompts=10, out_dir=None, filename=None))

    for dataset in DATASETS:
        for concurrency, num_prompts in levels.items():
            filename = f"{dataset}_c{concurrency}.json"
            if (out_dir / filename).exists() and not args.smoke:
                print(f"=== {filename}: already done, skipping ===")
                continue
            print(f"=== {args.label}: {dataset}, concurrency {concurrency}, {num_prompts} prompts ===")
            run(build_command(args.model, dataset, concurrency, num_prompts, out_dir, filename))
            save_metrics(out_dir / f"metrics_{dataset}_c{concurrency}.txt")

            result = json.loads((out_dir / filename).read_text())
            failed = num_prompts - result.get("completed", num_prompts)
            if failed:
                print(f"WARNING: {failed} requests failed in {filename}")

    print(f"\nDone. Results are in {out_dir}/")


if __name__ == "__main__":
    main()
