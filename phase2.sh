#!/usr/bin/env bash
# Phase 2: the same benchmark on the AWQ 4-bit model, compared with Phase 1's BF16 results.
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate          # the venv made by setup.sh (vllm, lm_eval, matplotlib)
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1   # cluster proxy must not handle local requests
trap 'python serve.py stop' EXIT   # always stop the server, even if something fails

MODEL=cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit   # vLLM detects the quantization from the model files

python serve.py start --label awq --model "$MODEL"
python bench.py --label awq --model "$MODEL"
python quality.py --label awq --model "$MODEL"   # GSM8K accuracy: what did 4-bit cost?
python serve.py stop

# Control run: vLLM 0.22 runs unquantized models (bf16) on its V2 model runner, but quantized ones
# (awq) on the older V1 runner. Run BF16 on V1 too, so bf16-v1 vs awq differs only in the weights.
# Speed only: the runner doesn't change the model's answers.
BF16_MODEL=Qwen/Qwen3-4B-Instruct-2507
VLLM_USE_V2_MODEL_RUNNER=0 python serve.py start --label bf16-v1 --model "$BF16_MODEL"
python bench.py --label bf16-v1 --model "$BF16_MODEL"
python serve.py stop

python plot.py --name phase2 bf16 bf16-v1 awq
