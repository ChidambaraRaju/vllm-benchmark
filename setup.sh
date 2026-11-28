#!/usr/bin/env bash
# One-time environment setup on the GPU container. Safe to re-run.
#
#   bash setup.sh                 # create .venv, install, download models + ShareGPT
#   SKIP_DOWNLOAD=1 bash setup.sh # skip the downloads
#
# Optional env vars:
#   HF_TOKEN   Hugging Face token (avoids rate limits)
#   HF_HOME    put the HF cache on a persistent volume if the container has one
#   VENV       venv path (default: .venv)
set -euo pipefail
cd "$(dirname "$0")"

VENV="${VENV:-.venv}"
PY_VERSION="${PY_VERSION:-3.12}"

echo "=== GPU ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Is this the GPU container?" >&2
  exit 1
fi
nvidia-smi -L
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "(Expect a MIG device, e.g. 'MIG 3g.20gb'. Note the profile in CLAUDE.md.)"

echo "=== uv ==="
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
uv --version

echo "=== venv: $VENV (python $PY_VERSION) ==="
if [ ! -d "$VENV" ]; then
  uv venv "$VENV" --python "$PY_VERSION"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

echo "=== install ==="
# The box's driver (550) supports CUDA up to 12.4. The default PyPI vLLM/torch builds are
# CUDA 13 (needs driver >= 580), so we use vLLM's CUDA 12.9 build and the matching torch.
# CUDA 12.x programs normally run on any 12.x driver (NVIDIA's minor-version compatibility).
# With driver >= 580 you can go back to: uv pip install -r requirements.txt --torch-backend=auto
VLLM_VERSION=$(sed -n 's/^vllm==//p' requirements.txt)
uv pip install -r requirements.txt --torch-backend=cu129 \
  --extra-index-url "https://wheels.vllm.ai/${VLLM_VERSION}/cu129"

echo "=== sanity check ==="
python - <<'EOF'
import torch, vllm, transformers
print(f"python ok | vllm {vllm.__version__} | torch {torch.__version__} "
      f"(cuda {torch.version.cuda}) | transformers {transformers.__version__}")
assert torch.cuda.is_available(), "torch cannot see the GPU (driver too old for this CUDA build?)"
p = torch.cuda.get_device_properties(0)
print(f"device: {p.name} | {p.total_memory / 2**30:.1f} GiB | {p.multi_processor_count} SMs")
EOF

if [ "${SKIP_DOWNLOAD:-0}" != "1" ]; then
  echo "=== download models ==="
  # Download now so a server start doesn't include a long download.
  hf download Qwen/Qwen3-4B-Instruct-2507
  hf download cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit
  hf download RedHatAI/Qwen3-4B-Instruct-2507-quantized.w8a8

  echo "=== download ShareGPT dataset ==="
  if [ ! -f data/ShareGPT_V3_unfiltered_cleaned_split.json ]; then
    hf download anon8231489123/ShareGPT_Vicuna_unfiltered ShareGPT_V3_unfiltered_cleaned_split.json \
      --repo-type dataset --local-dir data
  else
    echo "already in data/"
  fi
fi

echo
echo "Done. Next:"
echo "  source $VENV/bin/activate"
echo "  # quick check (a couple of minutes):"
echo "  python serve.py start --label smoke --model Qwen/Qwen3-4B-Instruct-2507"
echo "  python bench.py --label smoke --model Qwen/Qwen3-4B-Instruct-2507 --smoke"
echo "  python quality.py --label smoke --model Qwen/Qwen3-4B-Instruct-2507 --limit 20"
echo "  python serve.py stop"
echo "  # then: bash phase1.sh"
