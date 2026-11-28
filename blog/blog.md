# Weight-Only vs. Weight-and-Activation Quantization: Serving a 4B LLM with vLLM on a Third of an A100

![Cover: weight-only vs weight-and-activation quantization on an A100 MIG slice](images/cover.png)

## TL;DR

I served **Qwen3-4B-Instruct-2507** with **vLLM** on a single **A100 MIG slice (3g.20gb: 42 SMs, 20 GB)**
and benchmarked three versions of it under 1 to 128 concurrent users: **BF16**, **AWQ 4-bit**
(weight-only, W4A16) and **INT8 W8A8** (weights *and* activations quantized).

- **AWQ is the fastest per user at low load** (157 vs 72 tokens/s at 1 user, 2.2× BF16), but its
  advantage **shrinks with load and is gone at 128 users**. Its prefill is slower than BF16's, and it
  costs **5.5 points on GSM8K**.
- **W8A8 wins from 64 users up**: +24% throughput over AWQ and +23% over BF16 at 128 users, the lowest
  latency at every load, **50% more users within the latency targets**, and **no measurable accuracy loss**.
- The reason is the roofline: decode at low batch is **memory-bound** (fewer bytes wins), large batches
  and prefill are **compute-bound** (cheaper maths wins). Weight-only quantization only helps the first.
- Two **measurement traps** nearly made my first results wrong: the benchmark's *opening burst* was the
  P99, and fixed output lengths create *lockstep arrivals*. My first "max users" table was off by 2-4×.

| | BF16 | AWQ (W4A16) | **W8A8 (INT8)** |
|---|---|---|---|
| Output tokens/s, 1 user | 72 | **157** | 102 |
| Output tokens/s, 128 users (ShareGPT) | 2,192 | 2,172 | **2,701** |
| Max users within P99 TTFT < 1 s and TPOT < 50 ms (ShareGPT) | 64 | 64 | **96** |
| GSM8K (5-shot, strict-match) | 86.2% | 80.7% | **85.7%** |
| Cost per 1M output tokens at max users (illustrative) | $0.095 | $0.084 | **$0.072** |

---

## 1. The question

Small language models are attractive for serving because they fit on a fraction of a GPU. NVIDIA's
Multi-Instance GPU (MIG) lets you split an A100 into isolated slices; the **3g.20gb** profile gets 3/7 of
the compute and half the memory. So the practical question is:

> **How many users can one slice serve within a good chat experience (first token in under 1 s, at least
> 20 tokens/s while streaming), and which quantization actually moves that number?**

This project started as a hands-on follow-up to Chapter 9 of *Hands-on LLM Serving and Optimization*:
a baseline, then quantization, then tuning. Along the way it turned into a study of *why* different
quantization schemes win in different places, and of how easy it is to measure serving latency wrong.

## 2. Setup

**Hardware.** One 3g.20gb MIG slice of an A100-SXM4-40GB: 42 of 108 SMs, 19.5 GiB, about **778 GB/s** of
memory bandwidth (half the GPU) and about **121 TFLOPS** of dense BF16 compute (42/108 of 312).

**Models.** Qwen3-4B-Instruct-2507 is a plain transformer (36 layers, all full attention, grouped-query
attention with 8 KV heads), so its KV cache costs 2 × 36 × 8 × 128 × 2 bytes = **144 KiB per token** in BF16.

| Variant | Weights | Activations / maths | Weight memory |
|---|---|---|---|
| BF16 (`Qwen/Qwen3-4B-Instruct-2507`) | 16-bit | 16-bit | 7.64 GiB |
| AWQ (`cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit`) | 4-bit | **16-bit** (W4A16) | 3.29 GiB |
| W8A8 (`RedHatAI/Qwen3-4B-Instruct-2507-quantized.w8a8`) | 8-bit | **8-bit** (INT8 tensor cores) | 4.27 GiB |

Why INT8 and not FP8 or 4-bit activations? The A100 (Ampere) has **INT8 tensor cores at twice the BF16
rate, but no FP8 maths**. An FP8 model would be run as weight-only, and in vLLM 0.22 every format with
4-bit weights *and* quantized activations (NVFP4, W4A8) needs Hopper or Blackwell and falls back to
weight-only on Ampere. So on this GPU the real choice is **smaller weights (W4A16) or cheaper maths (W8A8)**.

**Engine.** vLLM 0.22.0 with default settings (prefix caching and chunked prefill on), `--max-model-len 8192`.

**Workloads**, generated with `vllm bench serve`:
- **ShareGPT**: real chat prompts (227 tokens on average) with their original reply lengths (204 on
  average, from 4 to 1,328 tokens).
- **Prefix Repetition**: 10 shared 512-token prefixes + a unique 256-token suffix per request, 256 output
  tokens. It tests prefix caching (think shared system prompts).

**Load.** 1, 8, 16, 32, 64, 96 and 128 requests in flight (a new request starts as soon as one finishes),
with 50 to 1,280 prompts per level. `--ignore-eos` makes every request generate its full length, so every
setup does exactly the same work, and greedy decoding keeps runs repeatable.

**Metrics.** Throughput, TTFT (time to first token), TPOT (time per output token) and ITL (gap between
tokens). The targets are judged on the **P99 in steady state** (section 6): **TTFT < 1 s** and **TPOT <
50 ms** (at least 20 tokens/s). **Max users** = the highest tested level that meets both.

**Quality.** GSM8K, all 1,319 questions, 5-shot, with lm-evaluation-harness against the running server.

## 3. Baseline: what limits a 4B model on a MIG slice?

Before measuring, I wrote down predictions from first principles. They're the best way to check you
understand what you're measuring.

**Decode is memory-bound.** At low batch, every new token means reading all the weights once, so
`max tokens/s ≈ bandwidth / weight bytes`. BF16: 778 GB/s ÷ 8.2 GB ≈ 95 tokens/s. **Measured: 72 tokens/s**
(TPOT 13.7 ms), which is about **77% of peak bandwidth**: normal for real kernels.

**Prefill is compute-bound.** About 2 × 4B = 8 GFLOP per prompt token gives an ideal ceiling of ~15k prompt
tokens/s. From two smoke-test points, TTFT ≈ 20 ms + 0.079 ms per prompt token, i.e. **roughly 12-13k
prompt tokens/s**.

**Prefix caching works exactly as predicted.** At 1 user, 40 of 50 Prefix Repetition requests reuse an
already cached prefix: expected hit rate 40 × 512 / (50 × 768) = 53.3%, **measured 53.3%**. The TTFT model
predicted ~48 ms on average; **measured 48 ms**.

**What eventually limits users is TPOT, not memory.** BF16 meets both targets up to 64 users on ShareGPT.
At 96 users, each decode step processes so many requests that P99 TPOT reaches 57 ms. Throughput flattens
too: +26× from 1 to 64 users, but only +17% from 64 to 128. The KV cache (72.8k tokens) was never the
limit on ShareGPT; on Prefix Repetition it reached 94% at 128 users.

## 4. Weight-only quantization (AWQ): great at low load, gone at high load

![Throughput vs users](images/fig_throughput.png)

| Output tokens/s (ShareGPT) | 1 user | 32 users | 64 users | 128 users |
|---|---|---|---|---|
| BF16 | 72 | 1,123 | 1,876 | 2,192 |
| AWQ | **157** | **1,663** | 2,126 | 2,172 |
| AWQ vs BF16 | **2.2×** | +48% | +13% | **±0%** |

*(Compared against BF16 on the same vLLM model runner; see section 6.)*

**At 1 user, speed follows bytes.** AWQ reads 2.3× fewer weight bytes per token and is 2.2× faster.

**Under load, the advantage disappears.** AWQ stores weights in 4 bits but still does the maths in 16 bits,
and has to unpack the weights first. With a big batch, the GPU's time goes into the matrix maths, not into
reading weights, so smaller weights stop helping. At 128 users AWQ's TPOT is even slightly *worse* than
BF16's (58 vs 54 ms mean).

**Prefill gets slower, not faster.** Prompt processing is compute-bound, and the 4-bit kernel adds work:
AWQ's TTFT is 15-25% *higher* than BF16's. Since TTFT is one of the two targets, AWQ ends up with the
**fewest users of all** on Prefix Repetition (64, against 96 for BF16).

**Quality drops by 5.5 points** on GSM8K (86.2% → 80.7%, each ±1 point). There was also a behavioural
change: AWQ often **doesn't stop after its answer**. It writes `#### 70000` and then carries on with
commentary, repeated "Final Answer" lines or new questions it makes up. That happened in 81% of its
answers, against 37% for BF16. This broke lm-eval's *flexible-extract* score (it takes the *last* number in
the text), which fell to 60%, so I report *strict-match* (the first `#### N`). In production, that extra
text would also be tokens you pay for.

## 5. Weights and activations (W8A8): cheaper maths wins under load

![ShareGPT: throughput and latency, BF16 vs AWQ vs W8A8](images/fig_phase3_sharegpt.png)

| | BF16 | AWQ | **W8A8** |
|---|---|---|---|
| Output tokens/s, 1 / 32 / 64 / 128 users (ShareGPT) | 72 / 1,123 / 1,876 / 2,192 | **157 / 1,663** / 2,126 / 2,172 | 102 / 1,525 / **2,442 / 2,701** |
| Steady-state P99 TTFT, 64 users (ShareGPT / Prefix) | 227 / 753 ms | 253 / 981 ms | **178 / 556 ms** |
| Steady-state P99 TPOT, 96 users (ShareGPT) | 53.6 ms ❌ | 61.9 ms ❌ | **44.1 ms** ✓ |
| **Max users (ShareGPT / Prefix)** | 64 / 96 | 64 / 64 | **96 / 128+** |
| GSM8K strict-match | 86.2% | 80.7% | **85.7%** |

**The crossover.** Up to 32 users AWQ generates the most tokens: decode is still mostly memory-bound, and
AWQ reads the fewest bytes. From 64 users up, W8A8 leads, and the gap grows with load (+15% over AWQ at
64 users, +24% at 128), because only W8A8 makes the maths itself cheaper.

**The lowest latency at every load.** INT8 tensor cores speed up prefill too: W8A8's TTFT is 20-30% lower
than BF16's. Its TPOT is the lowest from 64 users up. So it supports **96 users on ShareGPT** (vs 64) and
**at least 128 on Prefix Repetition** (it still passed at our highest level).

**One cost at low load.** At 1 user W8A8 reaches only ~61% of peak bandwidth (77% for BF16). My best
explanation, not yet confirmed with a profiler: every layer must first quantize its activations to INT8
on the fly, a small fixed cost that matters most when there's only one token per step.

**No quality loss.** 85.7% vs 86.2% is within the margin of error, and W8A8 stops after its answer like BF16
does (26% keep writing vs AWQ's 81%). Red Hat's model card reports ~100% recovery as well.

![GSM8K accuracy](images/fig_gsm8k.png)

**Memory almost never mattered.** Quantized weights free up KV cache (AWQ ~96k tokens, W8A8 ~88k vs BF16's
~65-73k), but at these prompt lengths only one run ran out: BF16 on vLLM's V1 runner at 128 users on Prefix
Repetition (99.9% KV usage, 91 preemptions, 6% less throughput). A long-context workload would make this
benefit visible; I left that for a follow-up.

![KV cache capacity](images/fig_kv_cache.png)

## 6. The measurement traps (my first results were wrong)

This is the part I learned the most from.

### Trap 1: the opening burst was the P99

`vllm bench serve --max-concurrency N --request-rate inf` sends **all N requests at the same moment** at
the start of each run. They queue behind each other for their first token. After that, arrivals spread
out. The burst is 5-10% of each run's requests, and P99 only looks at the slowest 1%.

I re-ran a few levels with per-request data (`--save-detailed`) and plotted every request's TTFT against
when it started:

![Every request's TTFT, W8A8, 64 users](images/fig_burst.png)

**Every request in the P99 tail was a burst request** (6 of 6 at 64 users, on both datasets). Without the
burst, P99 TTFT dropped from 1,023 to 172 ms (ShareGPT) and from 1,496 to 555 ms (Prefix Repetition).
My first max-users table said **32 / 16 users** for BF16 and AWQ; in steady state the answer is
**64 / 64-96**. The fix was simple: save per-request data and compute a **steady-state P99** that leaves
out each run's first N requests. The burst is not *wrong* (64 users can arrive at once after an outage),
but it answers a different question from "how many ongoing users can this server hold?".

### Trap 2: lockstep arrivals

Look at the right panel above: after the burst, Prefix Repetition requests start in **vertical stripes**,
groups of up to 14 arriving within a few milliseconds of each other, every ~6.5 s. Every request generates
exactly 256 tokens, so requests that start together finish together, and their replacements start
together again, for the whole run. 80% of gaps between request starts were under 2 ms, against a
75 ms median for ShareGPT, whose varying reply lengths spread arrivals out naturally.

Both datasets need about the same prefill work per second (~2k tokens/s), yet Prefix Repetition's TTFT was
3-4× higher. So I treat **ShareGPT as the main latency result**; Prefix Repetition stays fair *between*
models but is pessimistic in absolute terms. Random (Poisson) arrivals would remove the effect.

### Trap 3: a hidden difference in the engine

vLLM 0.22 runs unquantized models on its newer **V2 model runner** and quantized models on the older **V1
runner**. So "BF16 vs AWQ" silently compared two code paths. I added a control (BF16 forced onto V1).
The runners turned out to be equally fast, except that V1 reserves ~1.1 GiB more memory, leaving a smaller
KV cache. All quantization comparisons above use BF16 on V1.

### Trap 4: the evaluation metric

The GSM8K "flexible-extract" score made AWQ look 25 points worse than BF16; the real gap is 5.5 points.
The metric was measuring how much the model rambled after its answer, not its maths.

## 7. Recommendation and cost

**Serve W8A8 on this hardware.** It supports 50% more users than BF16 or AWQ on chat traffic (96 vs 64),
has the best latency at every load and keeps BF16's accuracy. Choose AWQ only for low-traffic, single-user
latency, where it's fastest, and accept its quality loss.

**Cost per 1M output tokens** at each setup's max users. This is illustrative: I assume **$1.50/hour for a
full A100 40GB**, so **$0.64/hour for the 3g slice** (3/7). Input tokens are ignored, and the GPU is
assumed to be fully used; scale the numbers to your own price.

| | Max users (ShareGPT) | Output tokens/s there | $ per 1M output tokens |
|---|---|---|---|
| BF16 | 64 | 1,876 | $0.095 |
| AWQ | 64 | 2,126 | $0.084 |
| **W8A8** | **96** | **2,491** | **$0.072 (−25%)** |

`cost = slice $/hour ÷ (tokens/s × 3,600) × 1,000,000`

## 8. Limitations and next steps

- **Mostly one run per setup.** A repeat of three W8A8 levels matched within ~1% for throughput and TPOT.
  Steady-state P99 removes the burst noise, but I didn't repeat every run.
- **One MIG profile**, on a GPU whose other slices may have been busy (they share its power budget).
- **Synthetic prefix data** with lockstep arrivals (section 6).
- **The W8A8 low-load explanation** is not confirmed with a profiler (profiling is limited on MIG).
- **Memory pressure** was barely tested; quantization's KV-cache benefit needs a long-context workload.

Next steps: a long-context workload (3k-token prompts) to make memory the bottleneck, scheduler tuning
(`max-num-batched-tokens`, an FP8 KV cache) on W8A8, Poisson arrivals, and speculative decoding.

## Appendix: running vLLM on a real cluster

Practical problems I hit, in case they save you time:

| Problem | Fix |
|---|---|
| Driver 550 supports CUDA ≤ 12.4; the default vLLM 0.22 wheel is built for CUDA 13 | Install vLLM's CUDA 12.9 build (`--extra-index-url https://wheels.vllm.ai/0.22.0/cu129`, `--torch-backend=cu129`) |
| The container sets `CUDA_VISIBLE_DEVICES=MIG-<uuid>`; vLLM 0.22 crashes parsing it | Start vLLM with `CUDA_VISIBLE_DEVICES=0` (the only visible device is the slice) |
| The cluster proxy also caught requests to `localhost` (503 on the health check) | `export no_proxy=localhost,127.0.0.1` |
| Quantized models crashed at startup: the FlashInfer sampler needs `nvcc` to compile | `VLLM_USE_FLASHINFER_SAMPLER=0` |
| `vllm bench serve` no longer uses greedy decoding by default | `--temperature 0` |

**Code and raw results:** [github.com/ChidambaraRaju/vllm-benchmark](https://github.com/ChidambaraRaju/vllm-benchmark). Four small scripts: `serve.py` (start/stop the
server), `bench.py` (runs `vllm bench serve`), `quality.py` (GSM8K via lm-eval), `plot.py` (charts,
steady-state P99, max users), plus one shell script per phase.
