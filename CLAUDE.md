# vLLM Benchmark — SLM Serving on a Single GPU

## Project goal
A hands-on follow-up to the book *"Hands-on LLM Serving and Optimization"*: deploy a ~4B parameter
small language model (SLM) with **vLLM** on a single GPU and **benchmark its inference performance**.

## Hardware target
- **20 GB MIG slice of an NVIDIA A100** (not a full GPU).
- Size every config for this budget. In BF16 a 4B model's weights take ~8 GB, which leaves ~10 GB for
  KV cache and activations.
- Expect MIG limits: no P2P/NVLink, and possibly reduced profiler support (nsys/ncu) and fewer
  `nvidia-smi` metrics per instance.

## Decisions so far
- **Model:** `Qwen/Qwen3.5-4B` (~4.66B params, Apache-2.0) with **reasoning (thinking) enabled**.
  - It is multimodal (image-text-to-text), but we benchmark **text only**. Turn off image inputs so the
    vision encoder doesn't take memory or profiling time.
  - BF16 weights are ~9.3 GB, which leaves roughly 8 GB for KV cache/state on the 20 GB slice.
  - Reasoning gives long outputs, so the workloads are **decode-heavy**. Cap `--max-model-len` well
    below the model's native maximum.
- **GPU:** probably the **MIG 3g.20gb** profile on an A100-40GB, which gives about 3/7 of the SMs and about
  half the memory bandwidth. Confirm this on the box with `nvidia-smi -L`.
- **Runtime:** the GPU environment is itself a container, so there is no Docker-in-Docker.
  Install vLLM directly into a venv there with `setup.sh` (uv/pip) and pin the version in
  `requirements.txt`. It needs a recent release that supports the `qwen3_5` architecture.
- **Load generator:** `vllm bench serve`. Add a small custom async client later only if we need it.

## Phases (go deep before going wide; each phase ends with charts and a short write-up)
1. **Baseline:** sweep concurrency and request rate across 2–3 workload shapes, using fixed-length
   synthetic prompts plus one realistic prompt set.
2. **vLLM tuning:** change one knob at a time against the baseline (`max_num_seqs`,
   `max_num_batched_tokens`, chunked prefill, prefix caching, `gpu_memory_utilization`, CUDA graphs vs.
   eager mode).
3. **Quantization:** BF16 vs. FP8 vs. AWQ/INT4 weights, plus FP8 KV cache. Compare speed and memory,
   with a light check on output quality.

## GPU time budget: ~12 h total
| Block | Budget | Notes |
|---|---|---|
| Setup and debugging | 1.5 h | Docker image, first server launch, smoke test |
| Phase 1: baseline | 3 h | Full concurrency sweep on all workloads + request-rate sweep + variance repeats |
| Phase 2: tuning | 3 h | ~6–8 configs; each one restarts the server and runs a reduced sweep |
| Phase 3: quantization | 2.5 h | ~4 configs + a small accuracy check |
| Buffer | 2 h | Reruns and surprises |

**Goodput latency targets:** TTFT < 1 s and TPOT < 50 ms.

**Implications for the code:**
- Sweeps must be **resumable**, skipping points that already have results.
- Support a `--smoke` mode for a tiny end-to-end check.
- Support a `--dry-run` mode that prints the planned runs and an estimated time.

## Code layout
```
setup.sh, requirements.txt   venv + pinned vLLM install on the GPU box (uv)
configs/server/*.yaml        vllm serve configs (args map 1:1 to CLI flags)
configs/sweeps/*.yaml        servers x workloads x experiments (concurrency / request_rate / repeats)
bench/run_sweep.py           orchestrator: start server -> warmup -> `vllm bench serve` per point
bench/server.py              server lifecycle (process group, /health, prefix-cache reset)
bench/metrics.py             polls /metrics during each run (KV usage, queue depth, preemptions)
analysis/plot.py             results -> report/summary.{csv,md} + PNG charts
results/<sweep>/<server>/<experiment>/<run_id>.{json,meta.json,metrics.jsonl,log}
```

## Commands (on the GPU box)
```bash
bash setup.sh && source .venv/bin/activate
python -m bench.run_sweep configs/sweeps/phase1.yaml --dry-run    # plan + estimate
python -m bench.run_sweep configs/sweeps/phase1.yaml --smoke      # tiny end-to-end check
python -m bench.run_sweep configs/sweeps/phase1.yaml              # full run, resumable
python -m bench.run_sweep configs/sweeps/phase1.yaml --only 'concurrency__balanced'   # filter
python -m analysis.plot results/phase1
```
Phase 2/3 add more `servers:` entries with `overrides:` (or a different `model:`) in a sweep YAML.

## Working rules
- **Do not install anything on this local machine** (Windows dev box). Code is written here and run on
  the remote GPU machine.
- Dependency or runtime issues are expected. We fix them when we run on the GPU, so don't block on them
  locally.
- Agree on scope before writing code. Discuss first, then implement.

## Status
- [ ] Define project scope (model choice, metrics, workloads, experiments)
- [ ] Write the code
- [ ] Run on GPU, debug, and collect results
- [ ] Analyze and write up findings
