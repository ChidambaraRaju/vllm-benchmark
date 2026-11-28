# vLLM Benchmark: Qwen3-4B-Instruct-2507 on an A100 MIG slice

![Weight-only vs weight-and-activation quantization on an A100 MIG slice](blog/images/cover.png)

Benchmarks [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) served with [vLLM](https://github.com/vllm-project/vllm)
on a 20 GB MIG slice (3g.20gb) of an NVIDIA A100, in three versions: BF16, AWQ 4-bit (weight-only) and
INT8 W8A8 (weights and activations). This is a hands-on follow-up to Chapter 9 of
*Hands-on LLM Serving and Optimization*.

**Read the full write-up:** [`blog/blog.md`](blog/blog.md). All details and numbers:
[`report/phases-1-3.md`](report/phases-1-3.md).

## Results

| | BF16 | AWQ (W4A16) | **W8A8 (INT8)** |
|---|---|---|---|
| Weight memory | 7.64 GiB | 3.29 GiB | 4.27 GiB |
| Output tokens/s, 1 user | 72 | **157** | 102 |
| Output tokens/s, 64 users (ShareGPT) | 1,876 | 2,126 | **2,442** |
| Output tokens/s, 128 users (ShareGPT) | 2,192 | 2,172 | **2,701** |
| Steady-state P99 TTFT, 64 users (ShareGPT) | 227 ms | 253 ms | **178 ms** |
| **Max users** within P99 TTFT < 1 s and TPOT < 50 ms (ShareGPT / Prefix) | 64 / 96 | 64 / 64 | **96 / 128+** |
| GSM8K (5-shot, strict-match, 1,319 questions) | 86.2% | 80.7% | **85.7%** |

BF16 numbers are from the V1 model runner, like the quantized models (see the notes below).

![Output tokens/s vs concurrent users](blog/images/fig_throughput.png)

**Key findings**
- **Weight-only quantization (AWQ) wins at low load and fades under load.** At 1 user it's 2.2× faster
  than BF16, because decode is memory-bound and AWQ reads 2.3× fewer bytes. At 128 users it's no faster
  than BF16: its maths is still 16-bit, and the batch is now compute-bound. Its prefill (TTFT) is
  15-25% slower than BF16's, and it loses 5.5 GSM8K points.
- **Weight-and-activation quantization (W8A8) wins from 64 users up.** INT8 tensor cores make the maths
  cheaper: +24% throughput over AWQ at 128 users, the lowest TTFT at every load, 50% more users within
  the targets on chat traffic, and no measurable accuracy loss.
- **Decode follows bandwidth.** At 1 user, BF16 and AWQ use 73-77% of the slice's ~778 GB/s.
- **Prefix caching behaves exactly as predicted** (53.3% hit rate predicted and measured).
- **Memory was rarely the limit** at these prompt lengths: only BF16 on vLLM's V1 runner ran out of KV
  cache (128 users, Prefix Repetition: 91 preemptions).
- **Cost per 1M output tokens** at each setup's max users (illustrative, $1.50/h per A100):
  BF16 $0.095, AWQ $0.084, **W8A8 $0.072**.

**Measurement notes** (details in the blog, section 6)
- **Steady-state P99.** `vllm bench serve` sends all N requests at once at the start of each run, and
  that opening burst *was* the P99. All P99s here leave out each run's first N requests (`plot.py`).
- **Lockstep arrivals.** With fixed output lengths, Prefix Repetition requests keep arriving in groups,
  so its TTFT is pessimistic. ShareGPT is the main latency result.
- **Model runner.** vLLM 0.22 runs BF16 on its V2 runner and quantized models on V1. A BF16-on-V1
  control (`bf16-v1`) showed the same speed, but a ~1.1 GiB smaller KV cache.

![Every request's TTFT: the opening burst](blog/images/fig_burst.png)

## How the benchmark works

| Phase | What changes | Script | Status |
|---|---|---|---|
| 1. Baseline | BF16 model, vLLM defaults | `phase1.sh` | done |
| 2. Weight-only quantization | [AWQ 4-bit](https://huggingface.co/cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit) model (W4A16), plus a BF16-on-V1 control | `phase2.sh` | done |
| 3. Weight + activation quantization | [INT8 W8A8](https://huggingface.co/RedHatAI/Qwen3-4B-Instruct-2507-quantized.w8a8) model | `phase3.sh` | done |
| 4. Tuning | One vLLM setting at a time on the AWQ server | `phase4.sh` | not run |

Each setup runs on two datasets, at 1, 8, 16, 32, 64, 96 and 128 concurrent requests, with
`--ignore-eos` (identical work for every setup) and greedy decoding:
- **ShareGPT:** real chat conversations.
- **Prefix Repetition:** synthetic prompts that share long prefixes, to test prefix caching.

Output quality is checked on GSM8K for BF16, AWQ and W8A8.

Hardware: one 3g.20gb MIG slice of an A100-SXM4-40GB (42 SMs, 19.5 GiB), driver 550, vLLM 0.22.0
(CUDA 12.9 build). Details: [`report/machine.md`](report/machine.md).

## Files

| File | Purpose |
|---|---|
| `setup.sh` | Creates the venv, installs pinned vLLM (CUDA 12.9 build), downloads the models and ShareGPT |
| `serve.py` | Starts or stops a vLLM server in the background |
| `bench.py` | Runs `vllm bench serve` (with per-request data) and saves results to `results/<label>/` |
| `quality.py` | GSM8K accuracy check with lm-evaluation-harness, run against the server |
| `plot.py` | Charts, a summary table (steady-state P99s) and max users within the latency targets, into `plots/<name>/` |
| `phase1.sh` ... `phase4.sh` | One script per phase: start server, benchmark, GSM8K, stop, plot |
| `blog/` | The write-up (`blog.md`), its images, and the scripts for the cover and the two extra figures |
| `report/` | `phases-1-3.md` (full report), `machine.md`, `environment.txt` (all versions), `writeup-notes.md` |
| `results/` | Raw results per setup (one JSON per run with per-request data, server log, `/metrics` snapshots) |
| `plots/` | Charts and tables per phase, and `all-setups/` with all four setups together |
| `checks/` | The opening-burst check (per-request data and scripts) |
| `logs/` | Output of every phase run |

## On the GPU box

```bash
bash setup.sh && source .venv/bin/activate
export no_proxy=localhost,127.0.0.1   # only needed if your cluster sets an HTTP proxy
python serve.py start --label smoke --model Qwen/Qwen3-4B-Instruct-2507
python bench.py --label smoke --model Qwen/Qwen3-4B-Instruct-2507 --smoke
python quality.py --label smoke --model Qwen/Qwen3-4B-Instruct-2507 --limit 20
python serve.py stop
bash phase1.sh
```

Then run `bash phase2.sh` and `bash phase3.sh`. Re-running a phase skips any run that already has results.
