# vLLM Benchmark — SLM Serving on a Single GPU

## Project goal
A hands-on follow-up to Chapter 9 of the book *"Hands-on LLM Serving and Optimization"*: serve a ~4B
small language model with **vLLM** on a single GPU and **benchmark it**. We follow the chapter's method
loosely (two datasets, baseline → quantized → tuning) and adapt it where it makes sense for us.
Design doc (local only, git-ignored): `docs/superpowers/specs/2026-11-19-simple-benchmark-design.md`.

**Keep the code simple.** The user must be able to read and understand every file. A first version
(a YAML sweep orchestrator) was replaced because it was too complicated. Don't add config layers,
classes or features without asking.

## Hardware target
- **20 GB MIG slice of an NVIDIA A100**, probably the **3g.20gb** profile (about 3/7 of the SMs and about
  half the memory bandwidth). Confirm this on the box with `nvidia-smi -L`.
- The A100 has no FP8 compute. FP8 weights or KV cache save memory but run through 16-bit math.
- MIG limits: no P2P/NVLink, and possibly fewer profiler or `nvidia-smi` metrics.

## Decisions
- **Models:** `Qwen/Qwen3-4B-Instruct-2507` (BF16, ~8 GB of weights),
  `cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit` (AWQ 4-bit, weight-only = W4A16) and
  `RedHatAI/Qwen3-4B-Instruct-2507-quantized.w8a8` (INT8 weights + INT8 activations = W8A8). A plain transformer (every layer is full
  attention, GQA with 8 KV heads), text only, and the Instruct-2507 variant has **no thinking mode**.
  KV cache = 2 x 36 layers x 8 KV heads x 128 head dim x 2 bytes = **144 KiB per token** (BF16).
  Requests go to `/v1/completions`, so no chat template is applied.
  - We first picked Qwen3.5-4B, then switched: it is a hybrid model (mostly Gated DeltaNet layers with
    a fixed-size state), so the KV-cache experiments in Phases 2-4 would show little.
  - No W4A4: on the A100, vLLM runs every 4-bit format (NVFP4 included) as weight-only W4A16.
    W8A8 INT8 is the weight+activation option that really runs on Ampere (INT8 tensor cores).
- **Datasets** (via `vllm bench serve`):
  - **ShareGPT:** real chats. The file is downloaded by `setup.sh` into `data/`.
  - **Prefix Repetition:** synthetic, generated on the fly. 10 shared 512-token prefixes + a unique
    256-token suffix per request, 256 output tokens. It tests prefix caching.
- **Load:** 7 concurrency levels, 1 / 8 / 16 / 32 / 64 / 96 / 128 requests in flight
  (50 / 160 / 320 / 480 / 640 / 960 / 1,280 prompts). 96 and 128 were added once the steady-state P99
  showed every setup meeting the targets at 64. At 128 users, Prefix Repetition needs ~71k KV tokens:
  more than BF16's cache, less than AWQ's or W8A8's.
  `--ignore-eos` so every setup does the same amount of work.
- **Prefix caching is always on** (the vLLM default).
- **Metrics:** total tok/s, output tok/s, TTFT, TPOT, ITL (mean + P99), KV cache size from the server log.
  Latency targets, judged on P99: TTFT < 1 s, TPOT < 50 ms. **Max users** = highest tested concurrency
  that meets both targets (`plot.py` -> `max_users.csv`).
  - The P99s are **steady state**: each run sends all its requests at once at the start, and that
    opening burst decided every P99 (check in `checks/w8a8-burstcheck/`). `bench.py` saves per-request
    data (`--save-detailed`) and `plot.py` leaves out each run's first <concurrency> requests.
    `summary.csv` has both versions. Older results without per-request data: `results/<label>/no-detail/`.
- **Quality:** GSM8K (5-shot, all 1,319 questions) via lm-evaluation-harness (`local-completions`
  against our server), for `bf16`, `awq`, `w8a8` and `awq-kvfp8` only. We report **strict-match**
  (first `#### N`): AWQ often keeps writing after its answer, which breaks flexible-extract.
- **Runtime:** the GPU environment is a container (no Docker-in-Docker). vLLM goes in a venv via
  `setup.sh`, pinned in `requirements.txt`. The driver is 550 (CUDA 12.4 max), so `setup.sh`
  installs vLLM's CUDA 12.9 build (`cu129`), not the default CUDA 13 build from PyPI.

## Phases
1. **BF16 baseline** (`phase1.sh`): label `bf16`.
2. **Quantized, weight-only** (`phase2.sh`): label `awq`, compared with `bf16`. Plus the control
   `bf16-v1`: vLLM 0.22 runs quantized models on its V1 model runner and BF16 on V2, so `bf16-v1`
   (BF16 forced to V1) is the fair baseline for every quantized model.
3. **Quantized, weights + activations** (`phase3.sh`): label `w8a8`, compared with `bf16-v1` and `awq`.
4. **Tuning** (`phase4.sh`): one change at a time on the AWQ server: `awq-mem95`
   (gpu-memory-utilization 0.95), `awq-seqs16` (max-num-seqs 16), `awq-mbt8k`
   (max-num-batched-tokens 8192), `awq-kvfp8` (kv-cache-dtype fp8).
   Optional extra: speculative decoding (n-gram, or a small Qwen3 draft model; this model has no MTP heads).

Estimated GPU time: about 22 min per server setup, about 2.25 h for all phases (budget ~12 h).

## Code layout
Code stays at the root, so every command runs from the repo root.
```
setup.sh, requirements.txt   venv + pinned vLLM, downloads models and ShareGPT (GPU box only)
serve.py                     start/stop one background vLLM server (log: results/<label>/server.log)
bench.py                     runs `vllm bench serve`: 2 datasets x 7 concurrency levels -> results/<label>/
quality.py                   GSM8K accuracy via lm-eval against the server -> results/<label>/gsm8k.json
plot.py                      results -> plots/<name>/{sharegpt,prefix,kv_cache}.png + gsm8k.png + summary.csv + max_users.csv
phase1.sh ... phase4.sh      one script per phase: start server -> bench -> stop -> plot
report/                      phases-1-3.md (full report), machine.md, environment.txt, writeup-notes.md
blog/                        blog.md (the write-up) + images/ + make_cover.py, make_figures.py
results/<label>/             raw results per setup (no-detail/ = older runs without per-request data)
plots/                       phase1..3 and all-setups (all four setups together)
checks/                      w8a8-burstcheck: the opening-burst check
logs/                        output of every phase run (phase*.out)
```
`bench.py` skips any result file that already exists, so re-running a phase continues where it stopped.

## Commands (on the GPU box)
```bash
bash setup.sh && source .venv/bin/activate
# smoke test
python serve.py start --label smoke --model Qwen/Qwen3-4B-Instruct-2507
python bench.py --label smoke --model Qwen/Qwen3-4B-Instruct-2507 --smoke
python quality.py --label smoke --model Qwen/Qwen3-4B-Instruct-2507 --limit 20
python serve.py stop
# phases
bash phase1.sh
bash phase2.sh
bash phase3.sh
bash phase4.sh                                     # not run yet
python plot.py --name compare bf16 awq awq-kvfp8   # any custom comparison
```

## Working rules
- The repo now lives on the GPU box itself (Linux container, see `report/machine.md`).
- Run phase scripts with their output in `logs/`, e.g. `bash phase1.sh > logs/phase1.out 2>&1`.
- Dependency or runtime issues are expected. We fix them when we run on the GPU, so don't block on them
  locally.
- Agree on scope before writing code. Discuss first, then implement.

## Status
- [x] Define project scope
- [x] Write the code
- [x] Run on GPU, debug, and collect results (phases 1-3; phase 4 not run)
- [x] Analyze and write up findings (`report/phases-1-3.md`, `blog/blog.md`)
