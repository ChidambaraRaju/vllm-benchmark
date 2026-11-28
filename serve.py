"""Start or stop a vLLM server in the background.

    python serve.py start --label bf16 --model Qwen/Qwen3-4B-Instruct-2507
    python serve.py start --label awq-mem95 --model cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit --gpu-memory-utilization 0.95
    python serve.py stop

Any extra flags after --label/--model are passed straight to `vllm serve`.
The server log goes to results/<label>/server.log (it contains the KV cache size).
"""
import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PORT = 8000
HEALTH_URL = f"http://127.0.0.1:{PORT}/health"
PID_FILE = Path("results/server.pid")
STARTUP_TIMEOUT_S = 20 * 60  # model download (if not cached) + load + compile + CUDA graphs

# Flags used by every server in every phase.
COMMON_FLAGS = [
    "--port", str(PORT),
    "--max-model-len", "8192",                         # well below the native max; we don't need long context
    "--seed", "0",
]


def is_healthy() -> bool:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=5) as r:
            return r.status == 200
    except OSError:
        return False


def start(label: str, model: str, extra_flags: list[str]) -> None:
    if is_healthy():
        sys.exit(f"A server is already running on port {PORT}. Run `python serve.py stop` first.")

    log_path = Path("results") / label / "server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["vllm", "serve", model, *COMMON_FLAGS, *extra_flags]
    print("Starting:", " ".join(cmd))
    print("Log:     ", log_path)

    # Append, so a re-run after a crash keeps the earlier log (plot.py reads the first KV cache line).
    log_file = open(log_path, "a")
    # The container sets CUDA_VISIBLE_DEVICES to the MIG slice's ID ("MIG-abde..."), but vLLM 0.22
    # expects a number there and crashes at startup. The container sees only this one slice,
    # so device 0 is the same GPU.
    # Quantized models (AWQ) run on vLLM's V1 model runner, whose default FlashInfer top-k/top-p
    # sampler is compiled on first use and needs nvcc, which this box doesn't have. Use the
    # PyTorch sampler instead. Our requests are greedy, so it only runs in vLLM's startup check.
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0"}
    # start_new_session=True puts vLLM and its worker processes in their own group,
    # so `stop` can kill all of them at once.
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
                            env=env)
    PID_FILE.write_text(str(proc.pid))

    t0 = time.time()
    while time.time() - t0 < STARTUP_TIMEOUT_S:
        if proc.poll() is not None:  # vLLM exited: show why
            print(f"vllm serve exited with code {proc.returncode}. Last log lines:")
            print("\n".join(log_path.read_text(errors="replace").splitlines()[-30:]))
            PID_FILE.unlink(missing_ok=True)
            sys.exit(1)
        if is_healthy():
            print(f"Server is ready after {time.time() - t0:.0f}s")
            return
        time.sleep(5)

    print(f"Server not ready after {STARTUP_TIMEOUT_S}s, stopping it.")
    stop()
    sys.exit(1)


def stop() -> None:
    if not PID_FILE.exists():
        print("No server PID file, nothing to stop.")
        return
    pid = int(PID_FILE.read_text())
    print(f"Stopping server (pid {pid})")
    try:
        os.killpg(pid, signal.SIGTERM)  # pid == process group id because of start_new_session
        for _ in range(60):  # wait up to 60 s for a clean exit
            time.sleep(1)
            os.killpg(pid, 0)  # raises ProcessLookupError once the group is gone
        print("Still running after 60s, forcing it.")
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    PID_FILE.unlink(missing_ok=True)
    time.sleep(5)  # give the GPU a moment to free its memory before the next server starts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["start", "stop"])
    parser.add_argument("--label", help="name for this server setup, e.g. bf16 or awq")
    parser.add_argument("--model", help="Hugging Face model id")
    args, extra_flags = parser.parse_known_args()  # unknown flags go to vllm serve

    if args.action == "start":
        if not args.label or not args.model:
            parser.error("start needs --label and --model")
        start(args.label, args.model, extra_flags)
    else:
        stop()


if __name__ == "__main__":
    main()
