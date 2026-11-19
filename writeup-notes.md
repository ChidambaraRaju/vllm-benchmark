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
- A100-40GB: ~1.55 TB/s. The 3g.20gb slice gets about half: ~0.75 TB/s (check this on the box).
- Use the real weight size from the server log (`Model loading took X GiB`), not the parameter count.
- BF16 at ~9 GB → roughly 80 tok/s at concurrency 1. AWQ should be noticeably faster, but not the full 4×:
  embeddings and some layers often stay 16-bit, and dequantizing has a cost.

**Prefill is compute bound.** Roughly `2 × parameters` FLOPs per prompt token:
- 4.66B params → ~9.3 GFLOP per token. A 3g slice has ~3/7 of 312 TFLOPS (BF16) ≈ 130 TFLOPS.
- Ideal ceiling is about 14k prompt tok/s; reality will be well below. Say why.

**A prediction worth testing: AWQ's advantage should shrink at high concurrency.** AWQ is W4A16:
the weights are 4-bit, but the math is still 16-bit. At concurrency 1 the bottleneck is reading
weights, so 4-bit helps a lot. At concurrency 64 the GPU is busier computing, so the gain narrows
and could even reverse. Show it on the throughput chart. This is a classic interview topic.

## 3. Explain the memory story (KV cache + the hybrid model)
- KV cache per token (standard attention) = `2 (K and V) × attention layers × KV heads × head dim × bytes`.
  Work it out from the model's `config.json` and compare it with the `GPU KV cache size` line in the log.
- **Qwen3.5 is a hybrid model.** Most layers use linear attention (Gated DeltaNet), which keeps a
  **fixed-size state per request** instead of a cache that grows with every token. Only some layers
  use full attention with a normal KV cache.
  - Check `config.json` for the layer pattern, and how vLLM reports cache size for it.
  - What this means: memory per request grows much more slowly with context than in the book's Qwen3-14B,
    so the book's point that KV cache limits concurrency may not apply in the same way. Whatever you
    find, explain it. **This is the most original part of the project.**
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

**Phase 3 (tuning)**: one line each on what the knob does inside the scheduler:
- `max-num-seqs`: caps the batch. Lower TPOT, more queueing (TTFT).
- `max-num-batched-tokens`: how much prefill fits in one step (chunked prefill). Trades TTFT against ITL.
- `gpu-memory-utilization`: KV cache size. Only matters if the cache was full (check the logs for preemptions).
- `kv-cache-dtype fp8`: twice the cache capacity. The A100 has no FP8 math, so expect memory gains, not speed.

## 5. Show the numbers are trustworthy
Mention these briefly (they show rigor):
- Warmup before measuring. The same prompts (same seed) across all setups. A different seed per
  concurrency level so the prefix cache doesn't leak between runs.
- `--ignore-eos` so every setup generates exactly the same number of tokens.
- Repeat 1–2 key runs and report the spread (e.g. "±3% run to run").
- **Limitations:** no thinking mode, synthetic prefix data, one MIG profile, P99 from a few hundred requests.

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
- What would you try next? Speculative decoding (Qwen3.5 has MTP heads), prefix-aware routing across
  replicas, prefill/decode disaggregation, LMCache for long shared contexts.

## 8. Presentation
- The README's top section: the problem, 3 charts (throughput vs users, P99 latency vs users, max-users
  bars), the results table and the recommendation. Details below.
- Keep the code small and readable, and say so. It's a strength, not a weakness.
