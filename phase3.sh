#!/usr/bin/env bash
# Phase 3: weight AND activation quantization (W8A8 INT8), compared with weight-only AWQ (W4A16).
# The A100 has INT8 tensor cores (2x the BF16 rate), so W8A8 makes the matrix maths itself cheaper,
# while AWQ only makes the weights smaller (its maths is still 16-bit).
# Baseline is bf16-v1: like every quantized model, W8A8 runs on vLLM's V1 model runner.
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate          # the venv made by setup.sh (vllm, lm_eval, matplotlib)
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1   # cluster proxy must not handle local requests
trap 'python serve.py stop' EXIT   # always stop the server, even if something fails

# INT8 weights (per channel) + INT8 activations (per token, computed on the fly). lm_head stays 16-bit.
MODEL=RedHatAI/Qwen3-4B-Instruct-2507-quantized.w8a8

python serve.py start --label w8a8 --model "$MODEL"
python bench.py --label w8a8 --model "$MODEL"
python quality.py --label w8a8 --model "$MODEL"   # GSM8K accuracy: what did 8-bit weights + activations cost?

python plot.py --name phase3 bf16-v1 awq w8a8
