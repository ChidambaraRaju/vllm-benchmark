"""Check output quality on GSM8K (grade-school math) against the running vLLM server.

    python quality.py --label awq --model cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit

Uses EleutherAI's lm-evaluation-harness, the standard tool behind most published GSM8K scores:
  - all 1,319 test questions, each shown after 5 solved example problems ("5-shot")
  - greedy decoding (no randomness), so the score is repeatable
  - the final number is pulled out of the model's answer and compared with the correct one
It sends requests to our server, so it needs no extra GPU memory.

Saves results/<label>/gsm8k.json. Skips the run if that file already exists.
Every question with the model's answer is in results/<label>/gsm8k_raw/.../samples_gsm8k_*.jsonl.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000/v1/completions"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--model", required=True, help="must match the model the server is running")
    parser.add_argument("--limit", type=int, help="only the first N questions (for a quick test)")
    args = parser.parse_args()

    out_file = Path("results") / args.label / "gsm8k.json"
    if out_file.exists() and not args.limit:
        print(f"{out_file} already exists, skipping")
        return
    raw_dir = Path("results") / args.label / "gsm8k_raw"  # lm-eval's own detailed output

    cmd = [
        "lm_eval",
        "--model", "local-completions",   # talk to an OpenAI-compatible server (ours)
        "--model_args", f"model={args.model},base_url={BASE_URL},num_concurrent=32,max_retries=3",
        "--tasks", "gsm8k",
        "--output_path", str(raw_dir),
        "--log_samples",                  # also save every prompt + answer (samples_gsm8k_*.jsonl), for debugging
        "--seed", "0",
    ]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    print("$", " ".join(cmd), flush=True)
    if subprocess.run(cmd).returncode != 0:
        sys.exit("lm_eval failed (see the output above). Is the server still running?")

    # lm-eval writes results_<timestamp>.json somewhere under raw_dir. Take the newest one.
    latest = max(raw_dir.rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
    scores = json.loads(latest.read_text())["results"]["gsm8k"]
    summary = {
        # strict-match: the first "#### <number>" in the answer, the format the examples show.
        # This is the score we report: some models (AWQ especially) keep writing after the answer,
        # and flexible-extract then picks up a number from that extra text.
        "strict_match": scores["exact_match,strict-match"],
        "strict_stderr": scores["exact_match_stderr,strict-match"],
        # flexible-extract: takes the last number in the answer, whatever the format
        "flexible_extract": scores["exact_match,flexible-extract"],
        "flexible_stderr": scores["exact_match_stderr,flexible-extract"],
        "num_questions": args.limit or 1319,
    }
    if args.limit:
        print("Quick test (--limit), not saving:", summary)
        return
    out_file.write_text(json.dumps(summary, indent=2))
    print(f"GSM8K accuracy (strict-match): {summary['strict_match']:.1%} (± {summary['strict_stderr']:.1%}), "
          f"saved to {out_file}")


if __name__ == "__main__":
    main()
