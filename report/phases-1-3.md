# Phases 1 to 3: what happened and what we found

Run on 2026-11-28 on one **3g.20gb MIG slice of an A100 40GB** (42 SMs, 19.5 GiB, ~778 GB/s,
~121 TFLOPS BF16; details in `machine.md`). vLLM 0.22.0 (CUDA 12.9 build), model
Qwen3-4B-Instruct-2507.

- Phase 1 = the BF16 model with vLLM defaults (label `bf16`).
- Phase 2 = the AWQ 4-bit model, weight-only (label `awq`), plus a control run `bf16-v1` (section 5).
- Phase 3 = an INT8 model with both weights and activations quantized (label `w8a8`), compared with
  `bf16-v1` and `awq` (section 6).
- Phase 4 (tuning vLLM settings) hasn't been run yet.

**In one line:** on this A100 slice, AWQ is best for low traffic (fastest per user up to ~32 users), and
W8A8 is best for everything else: the highest throughput from 64 users up, the lowest latency
everywhere, the most users within the targets (96 / 128+ vs 64 / 64 for AWQ), and BF16's accuracy.

> **Note:** an earlier version of this file reported "max users" of 32 / 16. Those numbers came from a
> measurement artefact (the opening burst, section 3) and are wrong. Everything below uses the corrected
> method. The old result files are kept in `results/<label>/no-detail/`.

---

## 1. How the benchmark works (short version)

- **Two datasets.** *ShareGPT*: real chat prompts (227 tokens on average) with their original reply
  lengths (204 on average, from 4 to 1,328). *Prefix Repetition*: synthetic prompts of 768 tokens = one
  of 10 shared 512-token prefixes + a unique 256-token suffix, always 256 output tokens. It tests prefix
  caching.
- **Seven load levels:** 1, 8, 16, 32, 64, 96, 128 requests in flight. As soon as one request finishes,
  the next one starts, so the number of active users stays constant. (96 and 128 were added after the
  burst fix in section 3, when every setup turned out to pass at 64.)
- **`--ignore-eos`:** every request generates its full output length. So every setup does exactly the
  same amount of work.
- **Greedy decoding** (`--temperature 0`): repeatable, and the same as older vLLM and the book.
- **Metrics:**
  - **TTFT** (time to first token): how long a user waits before text starts to appear.
  - **TPOT** (time per output token): the average gap between tokens after the first, per request.
  - **ITL** (inter-token latency): every single gap. Its P99 shows the occasional hiccup.
  - **Throughput:** tokens per second for the whole server.
- **Latency targets**, judged on the P99 (the slowest 1% of requests) **in steady state**, i.e. without
  each run's opening burst (section 3): TTFT < 1 s and TPOT < 50 ms. **Max users** = the highest tested
  level that meets both.
- **Quality:** GSM8K (grade-school maths, 1,319 questions, 5 worked examples in each prompt), scored with
  strict-match.
- Charts use a **log scale (base 2)** on the x-axis: each doubling of users gets the same width.

---

## 2. Problems we hit on the way, and the fixes

| # | Problem | Fix |
|---|---|---|
| 1 | The NVIDIA driver (550) only supports CUDA up to 12.4. The default vLLM 0.22 package needs CUDA 13. | `setup.sh` installs vLLM's **CUDA 12.9 build**. Newer CUDA 12.x programs run on older 12.x drivers. |
| 2 | An older vLLM (0.30, CUDA 13) in `~/.local` was picked up when the venv wasn't active. | Always `source .venv/bin/activate` first. The phase scripts do this themselves. |
| 3 | The container sets `CUDA_VISIBLE_DEVICES=MIG-abde…` (an ID, not a number). vLLM 0.22 crashes on that. | `serve.py` and `bench.py` start vLLM with `CUDA_VISIBLE_DEVICES=0`. The container only sees this one slice. |
| 4 | The cluster's web proxy also caught requests to `localhost`, so the server looked "not ready" (503). | The phase scripts set `no_proxy=localhost,127.0.0.1`. |
| 5 | The Prefix Repetition dataset needs at least 10 prompts (one per prefix). The warmup and smoke test used fewer. | Warmup and smoke test now use 10. |
| 6 | The benchmark tool no longer sends temperature 0 by default, so the server used the model's random sampling. | `bench.py` passes `--temperature 0`. |
| 7 | AWQ crashed at startup: vLLM's sampler for quantized models wanted to compile CUDA code, and there is no CUDA compiler here. | `serve.py` sets `VLLM_USE_FLASHINFER_SAMPLER=0` (PyTorch sampler). With greedy requests it only runs in vLLM's startup check. |
| 8 | GSM8K's "flexible-extract" score was unfair to AWQ (section 5). | We report **strict-match**. |
| 9 | BF16 and AWQ ran on different vLLM internals (the "model runner"). | Added the control run `bf16-v1` (section 5). |
| 10 | **P99 latency measured the opening burst of each run, not steady use** (section 3). | `bench.py` saves per-request data; `plot.py` computes a **steady-state P99**. All benchmarks were re-run. |

---

## 3. Two measurement pitfalls (important for reading every number)

### The opening burst

`vllm bench serve --max-concurrency N --request-rate inf` sends **all N requests at the same moment** at
the start of every run. They queue behind each other for their first token. After that, requests finish
at different times and new ones arrive spread out.

The burst is 5-10% of each run's requests, while P99 only looks at the slowest 1%. A check on W8A8 with
per-request data showed **every request in the P99 TTFT tail was a burst request**, in all three runs
checked:

| W8A8 run | P99 TTFT incl. burst | Slowest 1% that were burst requests | P99 TTFT without the burst |
|---|---|---|---|
| Prefix, 32 users | 906 ms | 5 of 5 | 473 ms |
| Prefix, 64 users | 1,496 ms | 6 of 6 | 555 ms |
| ShareGPT, 64 users | 1,023 ms | 6 of 6 | 172 ms |

After the burst, TTFT was flat for the rest of the run. ShareGPT's TPOT was affected too: short replies
that started during the burst had one long pause, which raised their average gap (P99 TPOT 51.1 ms incl.
burst, 30.5 ms without).

**The fix:** every run now saves each request's start time, TTFT and token gaps (`--save-detailed`), and
`plot.py` computes the P99 **without the first N requests** (N = the number of users). `summary.csv` has
both versions. With the burst included, P99 TTFT was 2-8× higher (e.g. BF16, ShareGPT, 64 users: 1,411
vs 228 ms), and the first max-users table (32 / 16) came entirely from the burst. The check itself is in
`checks/w8a8-burstcheck/`.

### Lockstep arrivals in Prefix Repetition

Every Prefix Repetition request generates exactly 256 tokens. So requests that start in the same step
**finish in the same step**, and their replacements start together again, for the whole run. It's the
burst effect, except it never ends.

| 64 users, BF16 V1 | ShareGPT | Prefix Repetition |
|---|---|---|
| Prompt tokens actually computed | ~227 | ~256 (the prefix comes from the cache) |
| Median gap between two request starts | ~75 ms | **~0.4 ms** |
| Gaps under 2 ms | 9% | **80%** |
| Requests starting in the same 50 ms | 1.6 on average, at most 5 | 4 on average, **up to 14** |
| Steady-state TTFT, mean / P99 | 114 / 227 ms | 479 / 753 ms |

Both datasets need about the same prefill work per second (~2k tokens/s), but Prefix Repetition's TTFT is
3-4× higher, because new requests keep arriving in groups. ShareGPT spreads out by itself, because reply
lengths vary so much.

**Consequences:** ShareGPT is the **main TTFT and max-users result**, closest to real traffic. Prefix
Repetition's TTFT is still fair *between* models (all see the same pattern), but pessimistic in absolute
terms. A possible fix: random (Poisson) arrivals with `--request-rate`.

---

## 4. Phase 1: the BF16 baseline

![Phase 1, ShareGPT](../plots/phase1/sharegpt.png)
![Phase 1, Prefix Repetition](../plots/phase1/prefix.png)

P99 = steady state (section 3).

| Dataset | Users | Output tok/s | TTFT mean / P99 (ms) | TPOT mean / P99 (ms) |
|---|---|---|---|---|
| ShareGPT | 1 | 72 | 37 / 79 | 13.7 / 13.9 |
| | 8 | 440 | 71 / 117 | 16.4 / 21.1 |
| | 16 | 847 | 79 / 126 | 17.8 / 22.3 |
| | 32 | 1,122 | 111 / 162 | 21.4 / 28.8 |
| | 64 | 1,876 | 188 / 228 | 30.8 / 40.4 |
| | 96 | 1,969 | 255 / 264 | 40.4 / **56.9** ❌ |
| | 128 | 2,190 | 335 / 361 | 54.1 / **73.0** ❌ |
| Prefix Repetition | 1 | 72 | 48 / 80 | 13.8 / 13.9 |
| | 8 | 463 | 167 / 284 | 16.7 / 17.2 |
| | 16 | 827 | 241 / 352 | 18.5 / 19.1 |
| | 32 | 1,379 | 404 / 563 | 21.7 / 22.8 |
| | 64 | 1,970 | 566 / 756 | 30.4 / 31.9 |
| | 96 | 2,319 | 680 / 816 | 38.8 / 40.8 |
| | 128 | 2,500 | 801 / 903 | 48.2 / **50.4** ❌ |

**Max users: ShareGPT 64, Prefix Repetition 96. GSM8K: 86.2% (± 1.0).**
Weights: 7.64 GiB. KV cache: 72,768 tokens (9.99 GiB).

### What it means

**Generating tokens (decode) is limited by memory bandwidth.** For each new token, the GPU reads all the
weights once. At 1 user: 8.2 GB every 13.7 ms ≈ 600 GB/s, about **77% of the slice's ~778 GB/s**. We
predicted ~90 tok/s from the theoretical peak and measured 72; real kernels reach about 75-80% of peak.

**Reading the prompt (prefill) is limited by compute.** From the smoke test, TTFT ≈ 20 ms fixed cost +
0.079 ms per prompt token: roughly 12-13k prompt tokens/s, against a theoretical ~15k for this slice.

**Prefix caching works exactly as expected.** At 1 user, 40 of 50 requests reuse a cached prefix: 40 ×
512 / (50 × 768) = 53.3%, and we measured **53.3%**. At 64 users, 65.6%, the highest possible. We
predicted a mean TTFT of ~48 ms at 1 user and measured **48 ms**.

**What limits users is TPOT, from 96 users up.** TTFT stays under the target at every level (steady
state). But each step processes a bigger batch, so every user's text comes more slowly: P99 TPOT passes
50 ms at 96 users on ShareGPT and at 128 on Prefix Repetition.

**Throughput flattens.** Output tok/s grows almost in proportion to users up to 64 (72 → 1,876, about
26×), then only +17% from 64 to 128 users on ShareGPT (+27% on Prefix Repetition). The slice is close to
its limit.

**The KV cache fills only at 128 users.** BF16's 72.8k-token cache peaked at 39% (ShareGPT) and 54%
(Prefix Repetition) at 64 users, 94% at 128 users on Prefix Repetition (1 request waiting, no
preemptions). Shared prefixes are stored once: 128 users need about 128 × 512 + 10 × 512 ≈ 71k tokens.

**ITL spikes come from prefill.** At 64 users, P99 ITL on Prefix Repetition is 186 ms, while P99 TPOT is
only 32 ms. Now and then a decode step has to share the GPU with new requests' prefill.

---

## 5. Phase 2: AWQ 4-bit (weight-only, W4A16)

![Phase 2, ShareGPT](../plots/phase2/sharegpt.png)
![Phase 2, Prefix Repetition](../plots/phase2/prefix.png)
![Phase 2, GSM8K](../plots/phase2/gsm8k.png)

### The control run (`bf16-v1`)

vLLM 0.22 runs unquantized models on its new **V2 model runner**, but quantized models on the older **V1
runner**. We re-ran BF16 on the V1 runner (`bf16-v1`), so that `bf16-v1` vs `awq` differs only in the
weights.

`bf16` vs `bf16-v1` (the runner's own effect):
- Throughput, TPOT and TTFT: **the same** up to 96 users (e.g. Prefix, 64 users: steady P99 TTFT 756 vs
  753 ms). An earlier comparison, with the burst included, suggested V1 had 10-25% worse TTFT. That was
  burst noise.
- **The one real difference: V1 keeps about 1.1 GiB more memory for itself,** so its KV cache is smaller
  (64.7-66.1k vs 72.8k tokens). That only matters once memory runs out: at 128 users on Prefix
  Repetition, V1 hit 99.9% KV use, with up to 83 requests waiting and 91 preemptions. Its throughput was
  6% lower than V2 there (2,350 vs 2,500 tok/s), and P99 TPOT 56.5 vs 50.4 ms.

### AWQ vs BF16, same runner

| | BF16 (`bf16-v1`) | AWQ | |
|---|---|---|---|
| Weights | 7.64 GiB | 3.29 GiB | −57% |
| KV cache | 64.7-66.1k tokens | 95.9-97.3k tokens | about +48% |
| Output tok/s, 1 user | 72 | 157 | **2.2×** |
| TPOT, 1 user | 13.7 ms | 6.2 ms | |
| Output tok/s, 32 users (ShareGPT / Prefix) | 1,123 / 1,383 | 1,663 / 1,867 | +48% / +35% |
| Output tok/s, 64 users | 1,876 / 1,969 | 2,126 / 2,158 | +13% / +10% |
| Output tok/s, 128 users | 2,192 / 2,350 | 2,172 / 2,376 | **about equal** |
| Mean TPOT, 128 users (ShareGPT) | 54.1 ms | 58.4 ms | AWQ slower |
| Mean TTFT, Prefix, 1 / 64 users | 47 / 562 ms | 54 / 703 ms | AWQ ~15-25% worse |
| Steady P99 TTFT, Prefix, 64 / 96 users | 753 / 823 ms | 981 / **1,031** ❌ | |
| **Max users (ShareGPT / Prefix)** | 64 / 96 | **64 / 64** | |
| GSM8K strict-match | 86.2% (from `bf16`) | 80.7% | **−5.5 points** |

### What it means

**At 1 user, speed follows the bytes read.** AWQ reads 2.3× fewer weight bytes per token and is 2.2×
faster. Both models use about 73-77% of the memory bandwidth.

**AWQ's advantage shrinks with load and is gone by 128 users, as predicted.** AWQ is "W4A16": weights
stored in 4 bits, but the maths is still done in 16 bits. With few users the GPU mostly waits for memory,
so smaller weights help a lot. With many users it's busy computing, and unpacking the 4-bit weights costs
extra work: 2.2× at 1 user, +35-48% at 32, +10-13% at 64, and **no gain at 128 users** (its TPOT is even
slightly worse than BF16's there).

**AWQ's prefill (TTFT) is slower than BF16's.** Prefill is compute-bound, and the 4-bit kernel adds work
there. So AWQ has the *fewest* max users of all setups on Prefix Repetition (64, failing on TTFT at 96),
although it generates fastest at low load. Its bigger KV cache never mattered: it peaked at 70% even at
128 users.

**Quality drops by about 5.5 points on GSM8K.** Strict-match goes from 86.2% to 80.7%; each score is ±1
point, so the difference is real.

**AWQ often doesn't stop after its answer.** After writing `#### 70000` it keeps going (commentary,
"Final Answer: 3 ✅" several times, new questions it invents) until the 256-token limit. This happened in
1,064 of 1,319 AWQ answers (81%), against 494 for BF16 (37%), counting answers with more than 15
characters after the first `#### N`. Because of this, the *flexible-extract* score (last number in the
text) fell to 60.1% for AWQ, which is why we report *strict-match*. In real use, the extra text would be
tokens nobody needs; our speed runs hide this, because `--ignore-eos` makes every request generate the
full length anyway.

---

## 6. Phase 3: W8A8 INT8 (weights and activations quantized)

![Phase 3, ShareGPT](../plots/phase3/sharegpt.png)
![Phase 3, Prefix Repetition](../plots/phase3/prefix.png)
![Phase 3, GSM8K](../plots/phase3/gsm8k.png)

### Why this model

AWQ only makes the weights smaller; its maths is still 16-bit, which is why it helped little under load.
To make the maths itself cheaper, the activations (the numbers flowing between layers) have to be
quantized too.

- **INT8 W8A8 is the option that really runs on an A100.** Its tensor cores do INT8 maths at twice the
  BF16 rate. vLLM runs it with prebuilt CUTLASS INT8 kernels (`CutlassInt8ScaledMMLinearKernel` in the log).
- **FP8 doesn't work here:** the A100 has no FP8 maths, so vLLM would turn an FP8 model into weight-only.
- **No W4A4 either.** In vLLM 0.22 every 4-bit format with quantized activations needs a newer GPU
  (NVFP4: Blackwell; W4A8: Hopper). On the A100 they fall back to weight-only (W4A16), like AWQ.

The model: [RedHatAI/Qwen3-4B-Instruct-2507-quantized.w8a8](https://hf.co/RedHatAI/Qwen3-4B-Instruct-2507-quantized.w8a8).
INT8 weights (one scale per output channel, SmoothQuant + GPTQ), INT8 activations quantized on the fly per
token, output layer kept 16-bit. Like every quantized model it runs on the V1 runner, so `bf16-v1` is the
fair baseline.

### Results

| | BF16 (`bf16-v1`) | AWQ (W4A16) | **W8A8 (INT8)** |
|---|---|---|---|
| Weights | 7.64 GiB | 3.29 GiB | **4.27 GiB** |
| KV cache | 64.7-66.1k tokens | 95.9-97.3k tokens | **88.0-89.4k tokens** |
| Output tok/s, 1 user | 72 | **157** | 102 |
| Mean TTFT, Prefix, 1 user | 47 ms | 54 ms | **37 ms** |
| Output tok/s, 32 users (ShareGPT / Prefix) | 1,123 / 1,383 | **1,663 / 1,867** | 1,525 / 1,788 |
| Output tok/s, 64 users | 1,876 / 1,969 | 2,126 / 2,158 | **2,442 / 2,495** |
| Output tok/s, 128 users | 2,192 / 2,350 | 2,172 / 2,376 | **2,701 / 2,994** |
| Steady P99 TTFT, 64 users (ShareGPT / Prefix) | 227 / 753 ms | 253 / 981 ms | **178 / 556 ms** |
| Steady P99 TPOT, 96 users (ShareGPT / Prefix) | 53.6 / 40.7 ms | 61.9 / 43.5 ms | **44.1 / 33.9 ms** |
| Peak KV use, Prefix, 128 users | 99.9% (91 preemptions) | 70% | 78% |
| **Max users (ShareGPT / Prefix)** | 64 / 96 | 64 / 64 | **96 / 128+** |
| **GSM8K strict-match** | 86.2% (from `bf16`) | 80.7% | **85.7% ± 1.0** |
| Answers that keep writing after `#### N` | 37% | 81% | **26%** |

"128+": W8A8 still passes at 128 users on Prefix Repetition (P99 TTFT 704 ms, TPOT 42.1 ms), the highest
level we tested, so its real limit is higher.

### What it means

**AWQ and W8A8 each win in a different place.** Up to 32 users, AWQ generates the most tokens per second:
decode is limited by memory, and AWQ reads the fewest bytes per token. From 64 users up, W8A8 leads, and
the gap grows with load: +15% over AWQ at 64 users, +24-26% at 128. With a big batch the matrix maths
dominates, and only W8A8 makes the maths cheaper. This is the weight-only vs weight-and-activation
difference in one chart.

**W8A8 has the lowest latency at every load level.** Prefill is compute-bound, so INT8 maths speeds it
up: TTFT 20-30% lower than BF16 (AWQ's is higher than BF16's). TPOT is also lowest from 64 users up. So
**W8A8 supports the most users**: 96 on ShareGPT (vs 64) and at least 128 on Prefix Repetition (vs 64-96).
On ShareGPT it reaches the TPOT limit at 128 users (61.0 ms).

**At 1 user, W8A8 uses memory bandwidth less efficiently.** It reads 4.6 GB every 9.6 ms, about 480 GB/s
or **61% of peak**, against 77% for BF16 and 73% for AWQ. A likely reason: before every layer, the
activations have to be converted to INT8 on the fly, a small extra step that costs relatively more with
only one token per step. So it reached 102 tok/s, not the predicted ~110. (Not verified with a profiler.)

**Quality is essentially unchanged.** 85.7% vs 86.2% is within the margin of error. W8A8 also stops after
its answer like BF16 does (26% keep writing, against AWQ's 81%). 8-bit weights plus 8-bit activations cost
far less accuracy (−0.5 points) than 4-bit weights (−5.5 points).

**The weights are smaller than estimated** (4.27 vs ~4.8 GiB), because the input embeddings and the output
layer share one 16-bit copy.

---

## 7. All setups side by side

| | Best at | Weak at |
|---|---|---|
| BF16 | Reference quality | Slowest at low load; smallest KV cache (runs out at 128 users on V1) |
| AWQ (W4A16) | Speed per user up to ~32 users; biggest KV cache | TTFT (fewest max users); no gain over BF16 at 128 users; quality (−5.5 points); keeps writing after its answers |
| W8A8 (INT8) | Throughput from 64 users up; lowest latency everywhere; most users; quality | Speed per user at low load (between BF16 and AWQ) |

**Where memory mattered:** only once, at 128 users on Prefix Repetition, for BF16 on the V1 runner (99.9%
KV use, 91 preemptions, 6% less throughput than V2 with its bigger cache). AWQ's and W8A8's bigger caches
were never needed at these loads (peaks of 70% and 78%). So the memory benefit of quantization barely
showed. A longer-context workload would show it (section 9).

---

## 8. Caveats

- **One run per setup**, plus one repeat for W8A8 at three levels. Throughput and TPOT were stable within
  about 1%. The steady-state P99s don't depend on the burst; with the burst included, P99 TTFT moved
  1-11% between runs.
- **Prefix Repetition's TTFT is pessimistic** because of the lockstep arrivals (section 3). ShareGPT is
  the main TTFT result.
- **Max users only counts the tested levels.** "64" means 64 passed and 96 failed; the true limit is
  somewhere in between. "128+" means it passed at our highest level.
- **The KV cache size differs a little between server starts** (up to ~2%, e.g. W8A8: 88,000 and 89,408
  tokens). Use each label's own server log.
- **The very first request of a run can be slow once** (W8A8, ShareGPT, 1 user: 221 ms against ~56 ms
  for the others). The steady-state P99 skips it.

---

## 9. Open questions (before phase 4)

1. **Memory pressure.** The KV cache only filled once (BF16 V1, 128 users). The phase 4 settings that make
   the cache bigger (`awq-mem95`, `awq-kvfp8`) will probably show little at these loads. The idea on the
   table: a long-context workload (random prompts, 3,072 tokens in, 512 out, ~3.6k tokens per request),
   which would fill every cache at 16-32 users. Set aside for now.
2. **Which model to tune in phase 4.** It was planned on AWQ, but W8A8 is now the stronger setup.
3. **Breaking the lockstep** in Prefix Repetition (random arrivals), if its TTFT should be reported in
   absolute terms.

## Where the files are

- Results: `results/bf16/`, `results/bf16-v1/`, `results/awq/`, `results/w8a8/` (one JSON per run with
  per-request data, server log, `/metrics` snapshots, GSM8K output). Older runs without per-request data:
  `results/<label>/no-detail/`.
- Charts and tables: `plots/phase1/`, `plots/phase2/`, `plots/phase3/`, and `plots/all-setups/` (all four
  setups together) — each with `summary.csv` (both P99 versions) and `max_users.csv`.
- The burst check: `checks/w8a8-burstcheck/` (results and the two scripts).
- Script output, in `logs/`: `phase1.out`, `phase2.out`, `phase2-v1.out`, `phase3.out` (first runs);
  `phase*-detailed.out` (re-run with per-request data); `phase*-c128.out` (96 and 128 users).
- In this folder: `machine.md` (hardware), `environment.txt` (all software versions),
  `writeup-notes.md` (points for the write-up).
