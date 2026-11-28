# Write-up notes: what to highlight for inference engineer roles

Interviewers don't care much that you ran `vllm bench serve`. They care whether you can **predict**
performance, **explain** what you measured, and **turn it into a decision**. Use this as a checklist
while writing up each phase.

---

## 1. Frame it as a real problem
One paragraph at the top of the write-up:
> "Serve a 4B chat model on a 20 GB slice of an A100 (a third of the GPU's cost). How many users can
> one slice handle within a 1 s first-token / 20 tok/s streaming target, and which optimizations
> actually move that number?"

Everything after that answers this question. End with the answer (section 6).

## 2. Predict before you measure (the strongest signal)
Write the estimate down **before** looking at results, then explain any gap.

**Decode is memory-bandwidth bound at low concurrency.** Every new token means reading all the weights once:
```
max tokens/s per request ≈ memory bandwidth / bytes of weights
```
- A100-40GB: ~1.55 TB/s. The 3g.20gb slice gets half: ~0.78 TB/s (confirmed: see `machine.md`).
- Use the real weight size from the server log (`Model loading took X GiB`), not the parameter count.
- BF16 at ~8 GB → roughly 90 tok/s at concurrency 1. AWQ should be noticeably faster, but not the full 4×:
  embeddings (tied, ~0.4B params here) and some layers often stay 16-bit, and dequantizing has a cost.

**Prefill is compute bound.** Roughly `2 × parameters` FLOPs per prompt token:
- 4.0B params → ~8 GFLOP per token. The 3g slice has 42 of the A100's 108 SMs: 42/108 × 312 TFLOPS (BF16) ≈ 121 TFLOPS.
- Ideal ceiling is about 15k prompt tok/s; reality will be well below. Say why.

**A prediction worth testing: AWQ's advantage should shrink at high concurrency.** AWQ is W4A16:
the weights are 4-bit, but the math is still 16-bit. At concurrency 1 the bottleneck is reading
weights, so 4-bit helps a lot. At concurrency 64 the GPU is busier computing, so the gain narrows
and could even reverse. Show it on the throughput chart. This is a classic interview topic.

## 3. Explain the memory story (KV cache)
- KV cache per token = `2 (K and V) × layers × KV heads × head dim × bytes`.
  For Qwen3-4B: 2 × 36 × 8 × 128 × 2 = **144 KiB per token** in BF16 (72 KiB with an FP8 cache).
  Compare it with the `GPU KV cache size` line in the server log.
- **Estimate the capacity before running** (rough; fix it with the real numbers from the log):
  - Budget = 0.90 × ~19.5 GiB ≈ 17.6 GiB. Minus weights, minus ~1–2 GiB for activations and CUDA graphs.
  - BF16: 17.6 − 7.5 (weights) − ~1.5 ≈ 8.5 GiB → **~60k tokens**.
  - AWQ: weights ~2.5–3 GiB → ~13 GiB → **~95k tokens**.
  - Demand at 64 users on Prefix Repetition: 64 × (768 + 256) ≈ 65k tokens without sharing,
    ~38k with the 10 shared prefixes cached. So **BF16 at 64 users is near the edge**, and AWQ
    has room. Check the periodic `GPU KV cache usage` / `Waiting` line in server.log
    (and `curl -s localhost:8000/metrics | grep preempt`) to see whether this held.
- **Why a plain transformer.** We first picked Qwen3.5-4B, a hybrid model: most of its layers are
  linear attention (Gated DeltaNet) with a fixed-size state per request, so the KV cache would hardly
  be a limit and the memory experiments would show little. Qwen3-4B has the same architecture family
  as the book's Qwen3-14B, so the chapter's reasoning carries over directly. One sentence on this choice
  in the write-up shows you think about the architecture before benchmarking.
- Phase 2: how much memory AWQ frees, and how much bigger the KV cache gets (`kv_cache.png`).

## 4. For each phase: hypothesis → result → explanation
Use the same three lines for every experiment. **Negative results count**: "mem95 changed nothing,
because the cache was never full at 64 users" shows understanding.

**Phase 1 (BF16 baseline)**
- Where throughput stops growing as users increase (the knee) and why (compute saturates or memory runs out).
- Why TTFT climbs with concurrency: queueing, plus new prompts competing with ongoing decodes.
- ShareGPT vs Prefix Repetition: how much prefix caching saved. Estimate it: about 2/3 of prompt tokens are reused.

**Phase 2 (AWQ)**
- Speed **and** quality in one table: tok/s, max users, GSM8K accuracy, weight memory, KV capacity.
- Is the accuracy difference real? GSM8K has 1,319 questions, so the standard error is ~1.3 points.
  A difference under ~3 points is probably noise. Say so.

**Phase 4 (tuning)**: one line each on what the knob does inside the scheduler:
- `max-num-seqs`: caps the batch. Lower TPOT, more queueing (TTFT).
- `max-num-batched-tokens`: how much prefill fits in one step (chunked prefill). Trades TTFT against ITL.
- `gpu-memory-utilization`: KV cache size. Only matters if the cache was full (KV cache usage near 100% with `Waiting > 0` in server.log, or the preemption counter in `/metrics`).
- `kv-cache-dtype fp8`: twice the cache capacity. The A100 has no FP8 math, so expect memory gains, not speed.

## 5. Show the numbers are trustworthy
Mention these briefly (they show rigor):
- Warmup before measuring. The same prompts (same seed) across all setups. A different seed per
  concurrency level so the prefix cache doesn't leak between runs.
- `--ignore-eos` so every setup generates exactly the same number of tokens.
- Repeat 1–2 key runs and report the spread (e.g. "±3% run to run").
- **Limitations:** a non-thinking model (no reasoning traces), synthetic prefix data, one MIG profile, P99 from a few hundred requests.

**Two measurement pitfalls we found (worth a paragraph: they show you question your own numbers):**
1. **The opening burst.** `vllm bench serve --max-concurrency N --request-rate inf` sends all N requests
   at the same moment at the start of every run. They queue for their first token, and they are 5-10% of
   each run, so they *are* the P99. Check on w8a8: every request in the P99 TTFT tail was a burst
   request. Without them, P99 TTFT was 2-8x lower (ShareGPT, 64 users, BF16: 1,411 -> 228 ms), and
   every setup met the targets at 64 users. Our first "max users" table (32/16) came entirely from the
   burst. Fix: per-request data (`--save-detailed`) and a steady-state P99 that skips each run's first N
   requests (`plot.py`).
2. **Lockstep arrivals in Prefix Repetition.** Every request generates exactly 256 tokens, so requests
   that start in the same step finish in the same step, and their replacements start together again,
   for the whole run. 80% of gaps between request starts were under 2 ms (median 0.4 ms), in groups of
   up to 14. ShareGPT spreads out by itself, because reply lengths vary from 4 to 1,328 tokens (median
   gap 75 ms). Same prefill work per second (about 2k tokens/s for both), but Prefix Repetition's
   steady-state TTFT is 3-4x higher (BF16 V1, 64 users: mean 479 vs 114 ms, P99 753 vs 227 ms).
   It's the burst effect again, except it never ends. Consequences: treat **ShareGPT as the main TTFT
   and max-users result**; Prefix Repetition's TTFT is still fair *between* models (same pattern for
   all) but pessimistic in absolute terms. A possible fix: random (Poisson) arrivals with
   `--request-rate`, which breaks the lockstep.

## 6. End with a decision, in numbers
- **Max users** per setup (`max_users.csv`): "BF16: 16 users, AWQ: 32 users within the targets".
- **Cost per 1M output tokens** = hourly price ÷ (output tok/s × 3600) × 1,000,000.
  Use a public A100 cloud price × 3/7 for the slice, and state the assumption.
- One-sentence recommendation: "Serve AWQ with X, Y. It handles N× more users per slice at a Z-point accuracy cost."

## 7. Questions to be ready for
- Why is decode memory bound but prefill compute bound? (arithmetic intensity)
- TTFT vs TPOT vs ITL: what does each tell you, and why use P99 instead of the mean?
- How do continuous batching and PagedAttention raise throughput?
- Why does AWQ speed things up, and when wouldn't it? Weight-only vs weight+activation quantization?
- Why not tensor parallelism here? (one slice, and MIG has no NVLink)
- What would you try next? Speculative decoding (n-gram or a small Qwen3 draft model), prefix-aware routing across
  replicas, prefill/decode disaggregation, LMCache for long shared contexts.

## 8. Presentation
- The README's top section: the problem, 3 charts (throughput vs users, P99 latency vs users, max-users
  bars), the results table and the recommendation. Details below.
- Keep the code small and readable, and say so. It's a strength, not a weakness.
