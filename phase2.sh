#!/usr/bin/env bash
# Phase 2: the same benchmark on the AWQ 4-bit model, compared with Phase 1's BF16 results.
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate          # the venv made by setup.sh (vllm, lm_eval, matplotlib)
trap 'python serve.py stop' EXIT   # always stop the server, even if something fails

MODEL=cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit   # vLLM detects the quantization from the model files

python serve.py start --label awq --model "$MODEL"
python bench.py --label awq --model "$MODEL"
python quality.py --label awq --model "$MODEL"   # GSM8K accuracy: what did 4-bit cost?

python plot.py --name phase2 bf16 awq
