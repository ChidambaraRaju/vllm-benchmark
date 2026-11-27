# vLLM Benchmark: Qwen3-4B-Instruct-2507 on an A100 MIG slice

Benchmarks [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) served with [vLLM](https://github.com/vllm-project/vllm)
on a 20 GB MIG slice of an NVIDIA A100. This is a hands-on follow-up to Chapter 9 of
*Hands-on LLM Serving and Optimization*.

| Phase | What changes | Script |
|---|---|---|
| 1. Baseline | BF16 model, vLLM defaults | `phase1.sh` |
| 2. Quantization | [AWQ 4-bit](https://huggingface.co/cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit) model | `phase2.sh` |
| 3. Tuning | One vLLM setting at a time on the AWQ server | `phase3.sh` |

Each setup runs on two datasets, at 1, 8, 16, 32 and 64 concurrent requests:
- **ShareGPT:** real chat conversations.
- **Prefix Repetition:** synthetic prompts that share long prefixes, to test prefix caching.

Output quality is checked on GSM8K for BF16, AWQ and the FP8 KV cache run.

## Files

| File | Purpose |
|---|---|
| `setup.sh` | Creates the venv, installs pinned vLLM, downloads the models and ShareGPT |
| `serve.py` | Starts or stops a vLLM server in the background |
| `bench.py` | Runs `vllm bench serve` and saves results to `results/<label>/` |
| `quality.py` | GSM8K accuracy check with lm-evaluation-harness, run against the server |
| `plot.py` | Charts, a summary table and max users within the latency targets, into `plots/<name>/` |

## On the GPU box

```bash
bash setup.sh && source .venv/bin/activate
python serve.py start --label smoke --model Qwen/Qwen3-4B-Instruct-2507
python bench.py --label smoke --model Qwen/Qwen3-4B-Instruct-2507 --smoke
python quality.py --label smoke --model Qwen/Qwen3-4B-Instruct-2507 --limit 20
python serve.py stop
bash phase1.sh
```

Then run `bash phase2.sh` and `bash phase3.sh`. Re-running a phase skips any run that already has results.
