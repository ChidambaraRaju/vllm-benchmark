"""Burst check: re-run a few W8A8 levels exactly like bench.py, plus --save-detailed (per-request data).
Run from the repo root with the venv active and a w8a8 server running. Results -> checks/w8a8-burstcheck/."""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
import bench  # same flags as the real runs

MODEL = "RedHatAI/Qwen3-4B-Instruct-2507-quantized.w8a8"
OUT = Path("checks/w8a8-burstcheck")
OUT.mkdir(parents=True, exist_ok=True)

bench.run(bench.build_command(MODEL, "prefix", concurrency=4, num_prompts=10, out_dir=None, filename=None))  # warmup
for dataset, c in [("prefix", 32), ("prefix", 64), ("sharegpt", 64)]:
    cmd = bench.build_command(MODEL, dataset, c, bench.PROMPTS_PER_CONCURRENCY[c], OUT, f"{dataset}_c{c}.json")
    bench.run(cmd + ["--save-detailed"])
print("burst check done")
