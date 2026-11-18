#!/usr/bin/env bash
# One-time environment setup on the GPU container. Safe to re-run.
#
#   bash setup.sh                 # create .venv, install, download model
#   SKIP_DOWNLOAD=1 bash setup.sh # skip the model pre-download
#
# Optional env vars:
#   HF_TOKEN   Hugging Face token (avoids rate limits)
#   HF_HOME    put the HF cache on a persistent volume if the container has one
#   VENV       venv path (default: .venv)
set -euo pipefail
cd "$(dirname "$0")"

VENV="${VENV:-.venv}"
MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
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
# --torch-backend=auto picks the PyTorch CUDA build that matches the installed driver.
uv pip install -r requirements.txt --torch-backend=auto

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
  echo "=== pre-download $MODEL ==="
  # Download now so the server's startup timeout doesn't include the download.
  hf download "$MODEL"
fi

echo
echo "Done. Next:"
echo "  source $VENV/bin/activate"
echo "  python -m bench.run_sweep configs/sweeps/phase1.yaml --dry-run"
echo "  python -m bench.run_sweep configs/sweeps/phase1.yaml --smoke"
