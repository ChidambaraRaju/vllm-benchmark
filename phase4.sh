#!/usr/bin/env bash
# Phase 4: tune vLLM on top of the AWQ server, changing ONE setting at a time.
# Compare every run against Phase 2's `awq` results.
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate          # the venv made by setup.sh (vllm, lm_eval, matplotlib)
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1   # cluster proxy must not handle local requests
trap 'python serve.py stop' EXIT   # always stop the server, even if something fails

MODEL=cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit

# run LABEL [extra vllm serve flags...]
run() {
  local label=$1; shift
  python serve.py start --label "$label" --model "$MODEL" "$@"
  python bench.py --label "$label" --model "$MODEL"
  # Only the FP8 KV cache can change the model's answers, so only it gets a GSM8K check.
  if [ "$label" = "awq-kvfp8" ]; then
    python quality.py --label "$label" --model "$MODEL"
  fi
  python serve.py stop
}

# More GPU memory for the KV cache (default 0.90). Does a bigger cache help at concurrency 64?
run awq-mem95  --gpu-memory-utilization 0.95

# At most 16 requests batched together. At concurrency 64 the rest wait in a queue:
# expect higher TTFT, lower ITL.
run awq-seqs16 --max-num-seqs 16

# Allow more prompt tokens per scheduler step. Prefill finishes faster (lower TTFT), but the
# running requests' decode steps get slower while it happens (higher ITL).
run awq-mbt8k  --max-num-batched-tokens 8192

# Store the KV cache in 8 bits instead of 16: about twice as many tokens fit.
# Lower precision can change answers, so this one also runs the GSM8K check.
run awq-kvfp8  --kv-cache-dtype fp8

python plot.py --name phase4 awq awq-mem95 awq-seqs16 awq-mbt8k awq-kvfp8
