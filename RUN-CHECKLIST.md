# Run-day checklist (temporary: delete after the GPU run)

## 0. Before you start
- [ ] Optional: make an HF read token, then on the box `export HF_TOKEN=hf_...`

## 1. On the box (~15 min)
```bash
nvidia-smi -L                      # note the MIG profile (expect 3g.20gb)
df -h .  ~                         # need ~25 GB free: models ~11 GB + venv/torch ~10 GB
tmux new -s bench                  # if missing: use nohup in step 4
bash setup.sh
```
- [ ] Sanity check prints about **19.5 GiB and 42 SMs**. Different numbers = different profile:
      update CLAUDE.md and expect different results.
- [ ] If the home folder isn't persistent, `export HF_HOME=/persistent/path` **before** `setup.sh`.
- [ ] Save the environment for the write-up's "Setup" section (MIG profile, driver, CUDA, all versions):
```bash
source .venv/bin/activate
mkdir -p results
{ nvidia-smi -L; nvidia-smi; uv pip freeze; } > results/environment.txt
```

## 2. Smoke test (~10 min)
```bash
source .venv/bin/activate
python serve.py start --label smoke --model Qwen/Qwen3-4B-Instruct-2507
grep -E "KV cache size|Model loading took" results/smoke/server.log
```
- [ ] "Server is ready after Ns".
- [ ] Weights ~7.5 GiB, KV cache ~60k tokens. **Write both down** (they test the estimate).

```bash
python bench.py --label smoke --model Qwen/Qwen3-4B-Instruct-2507 --smoke
python -c "import json; d=json.load(open('results/smoke/prefix_c1.json')); print({k: d.get(k) for k in ['completed','output_throughput','total_token_throughput','p99_ttft_ms','p99_tpot_ms','p99_itl_ms']})"
```
- [ ] No `WARNING: N requests failed`.
- [ ] **None of the six values is `None`.** A `None` = vLLM renamed a field: fix `plot.py` before the phases.
- [ ] `results/smoke/metrics_prefix_c1.txt` exists, and `grep -iE "preempt|prefix_cache" results/smoke/metrics_prefix_c1.txt`
      shows counters. Note their exact names for the analysis later.
- [ ] Output tok/s at c=1 roughly **90**. Note how far off it is either way.

```bash
python quality.py --label smoke --model Qwen/Qwen3-4B-Instruct-2507 --limit 20
```
- [ ] Score plausible (likely **above 70%**). If not, read the answers:
      `head -c 3000 results/smoke/gsm8k_raw/*/samples_gsm8k_*.jsonl`
      (cut off? ignoring the `####` format? rambling into new questions?)

```bash
python plot.py --name smoke smoke   # check that the charts get written
python serve.py stop
```
- [ ] `plots/smoke/` has 4 PNGs + 2 CSVs.

## 3. The one thing to watch live
(The counters are saved after every run anyway; this is just to see it happen.)
During **bf16, Prefix Repetition, c=64** (end of phase 1), in a second tmux window:
```bash
grep "KV cache usage" results/bf16/server.log | tail -3
curl -s localhost:8000/metrics | grep -i preempt
```
- [ ] KV usage near 100% with `Waiting > 0`, or preemptions > 0? Then "BF16 runs out of KV cache
      at 64 users" holds, which is a key point for the write-up.

## 4. Phases (~2.25 h)
```bash
bash phase1.sh 2>&1 | tee phase1.out     # ~25 min, look at plots/phase1/ before going on
bash phase2.sh 2>&1 | tee phase2.out     # ~25 min
bash phase3.sh 2>&1 | tee phase3.out     # ~1.5 h
# without tmux:
# nohup bash -c 'bash phase1.sh && bash phase2.sh && bash phase3.sh' > phases.out 2>&1 &
```
- [ ] If something crashes, **re-run the same phase**. Finished runs are skipped.

## 5. Afterwards
- [ ] Commit `results/` and `plots/` from the box, or copy them back
      (`.gitignore` already leaves out smoke results and GSM8K raw files).
- [ ] Update the GSM8K noise threshold in `writeup-notes.md` with the real scores
      (~±0.9 points at ~87%).
- [ ] Delete this file.
