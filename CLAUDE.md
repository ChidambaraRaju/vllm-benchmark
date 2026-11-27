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
- **Models:** `Qwen/Qwen3-4B-Instruct-2507` (BF16, ~8 GB of weights) and
  `cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit` (AWQ 4-bit). A plain transformer (every layer is full
  attention, GQA with 8 KV heads), text only, and the Instruct-2507 variant has **no thinking mode**.
  KV cache = 2 x 36 layers x 8 KV heads x 128 head dim x 2 bytes = **144 KiB per token** (BF16).
  Requests go to `/v1/completions`, so no chat template is applied.
  - We first picked Qwen3.5-4B, then switched: it is a hybrid model (mostly Gated DeltaNet layers with
    a fixed-size state), so the KV-cache experiments in Phases 2-3 would show little.
- **Datasets** (via `vllm bench serve`):
  - **ShareGPT:** real chats. The file is downloaded by `setup.sh` into `data/`.
  - **Prefix Repetition:** synthetic, generated on the fly. 10 shared 512-token prefixes + a unique
    256-token suffix per request, 256 output tokens. It tests prefix caching.
- **Load:** 5 concurrency levels, 1 / 8 / 16 / 32 / 64 requests in flight (50 / 160 / 320 / 480 / 640 prompts).
  `--ignore-eos` so every setup does the same amount of work.
- **Prefix caching is always on** (the vLLM default).
- **Metrics:** total tok/s, output tok/s, TTFT, TPOT, ITL (mean + P99), KV cache size from the server log.
  Latency targets, judged on P99: TTFT < 1 s, TPOT < 50 ms. **Max users** = highest tested concurrency
  that meets both targets (`plot.py` -> `max_users.csv`).
- **Quality:** GSM8K (5-shot, all 1,319 questions) via lm-evaluation-harness (`local-completions`
  against our server), for `bf16`, `awq` and `awq-kvfp8` only.
- **Runtime:** the GPU environment is a container (no Docker-in-Docker). vLLM goes in a venv via
  `setup.sh`, pinned in `requirements.txt`.

## Phases
1. **BF16 baseline** (`phase1.sh`): label `bf16`.
2. **Quantized** (`phase2.sh`): label `awq`, compared with `bf16`.
3. **Tuning** (`phase3.sh`): one change at a time on the AWQ server: `awq-mem95`
   (gpu-memory-utilization 0.95), `awq-seqs16` (max-num-seqs 16), `awq-mbt8k`
   (max-num-batched-tokens 8192), `awq-kvfp8` (kv-cache-dtype fp8).
   Optional extra: speculative decoding (n-gram, or a small Qwen3 draft model; this model has no MTP heads).

Estimated GPU time: about 22 min per server setup, about 2.25 h for all phases (budget ~12 h).

## Code layout
```
setup.sh, requirements.txt   venv + pinned vLLM, downloads models and ShareGPT (GPU box only)
serve.py                     start/stop one background vLLM server (log: results/<label>/server.log)
bench.py                     runs `vllm bench serve`: 2 datasets x 5 concurrency levels -> results/<label>/
quality.py                   GSM8K accuracy via lm-eval against the server -> results/<label>/gsm8k.json
plot.py                      results -> plots/<name>/{sharegpt,prefix,kv_cache}.png + gsm8k.png + summary.csv + max_users.csv
phase1.sh phase2.sh phase3.sh   one script per phase: start server -> bench -> stop -> plot
writeup-notes.md             what to highlight in the write-up for inference engineer roles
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
python plot.py --name compare bf16 awq awq-kvfp8   # any custom comparison
```

## Working rules
- **Do not install anything on this local machine** (Windows dev box). Code is written here and run on
  the remote GPU machine.
- Dependency or runtime issues are expected. We fix them when we run on the GPU, so don't block on them
  locally.
- Agree on scope before writing code. Discuss first, then implement.

## Status
- [x] Define project scope
- [x] Write the code
- [ ] Run on GPU, debug, and collect results
- [ ] Analyze and write up findings
