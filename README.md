# vLLM Benchmark: Qwen3.5-4B on an A100 MIG slice

Benchmarks [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) served with [vLLM](https://github.com/vllm-project/vllm)
on a 20 GB MIG slice of an NVIDIA A100. This is a hands-on follow-up to Chapter 9 of
*Hands-on LLM Serving and Optimization*.

| Phase | What changes | Script |
|---|---|---|
| 1. Baseline | BF16 model, vLLM defaults | `phase1.sh` |
| 2. Quantization | [AWQ 4-bit](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit) model | `phase2.sh` |
| 3. Tuning | One vLLM setting at a time on the AWQ server | `phase3.sh` |

Each setup runs on two datasets, at 1, 16 and 64 concurrent requests:
- **ShareGPT:** real chat conversations.
- **Prefix Repetition:** synthetic prompts that share long prefixes, to test prefix caching.

## Files

| File | Purpose |
|---|---|
| `setup.sh` | Creates the venv, installs pinned vLLM, downloads the models and ShareGPT |
| `serve.py` | Starts or stops a vLLM server in the background |
| `bench.py` | Runs `vllm bench serve` and saves results to `results/<label>/` |
| `plot.py` | Draws charts and a summary table into `plots/<name>/` |

## On the GPU box

```bash
bash setup.sh && source .venv/bin/activate
python serve.py start --label smoke --model Qwen/Qwen3.5-4B
python bench.py --label smoke --model Qwen/Qwen3.5-4B --smoke
python serve.py stop
bash phase1.sh
```

Then run `bash phase2.sh` and `bash phase3.sh`. Re-running a phase skips any run that already has results.
