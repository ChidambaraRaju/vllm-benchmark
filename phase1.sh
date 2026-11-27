#!/usr/bin/env bash
# Phase 1: BF16 baseline. vLLM defaults (plus the common flags in serve.py).
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate          # the venv made by setup.sh (vllm, lm_eval, matplotlib)
trap 'python serve.py stop' EXIT   # always stop the server, even if something fails

MODEL=Qwen/Qwen3-4B-Instruct-2507

python serve.py start --label bf16 --model "$MODEL"
python bench.py --label bf16 --model "$MODEL"
python quality.py --label bf16 --model "$MODEL"   # GSM8K accuracy

python plot.py --name phase1 bf16
