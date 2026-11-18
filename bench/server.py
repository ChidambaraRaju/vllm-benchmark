"""Launch, health-check and stop a `vllm serve` process."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

from .config import ServerConfig
from .http_util import http_request


class ServerStartError(RuntimeError):
    pass


def _tail(path: Path, n: int = 40) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return "<no log>"


class VLLMServer:
    """Context manager around a `vllm serve` subprocess.

    With `external_url` set, nothing is launched; we just check that the URL is healthy.
    Use that for debugging against a server you started by hand.
    """

    def __init__(self, cfg: ServerConfig, log_path: Path, external_url: str | None = None):
        self.cfg = cfg
        self.log_path = log_path
        self.external_url = external_url.rstrip("/") if external_url else None
        self.proc: subprocess.Popen | None = None
        self._log_file = None
        self.startup_s: float | None = None

    @property
    def base_url(self) -> str:
        return self.external_url or self.cfg.base_url

    def is_healthy(self) -> bool:
        status, _ = http_request(f"{self.base_url}/health", timeout=5)
        return status == 200

    def is_alive(self) -> bool:
        if self.external_url:
            return self.is_healthy()
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        if self.external_url:
            if not self.is_healthy():
                raise ServerStartError(f"external server {self.base_url} is not healthy")
            return
        if self.is_healthy():
            raise ServerStartError(
                f"something is already serving on {self.base_url}; stop it or use --server-url")

        env = os.environ.copy()
        env.update(self.cfg.env)
        cmd = self.cfg.serve_cmd()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "a", encoding="utf-8")
        self._log_file.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} $ {' '.join(cmd)}\n")
        self._log_file.flush()
        print(f"[server] starting {self.cfg.name}: {' '.join(cmd)}")
        print(f"[server] log: {self.log_path}")

        t0 = time.monotonic()
        # New session so we can signal the whole process group (vLLM spawns engine workers).
        self.proc = subprocess.Popen(cmd, stdout=self._log_file, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True)
        deadline = t0 + self.cfg.startup_timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise ServerStartError(
                    f"vllm serve exited with code {self.proc.returncode}. Log tail:\n"
                    f"{_tail(self.log_path)}")
            if self.is_healthy():
                self.startup_s = time.monotonic() - t0
                print(f"[server] healthy after {self.startup_s:.0f}s")
                return
            time.sleep(5)
        self.stop()
        raise ServerStartError(f"server not healthy after {self.cfg.startup_timeout_s}s. "
                               f"Log tail:\n{_tail(self.log_path)}")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            print(f"[server] stopping {self.cfg.name}")
            self._signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                print("[server] did not exit after SIGTERM, sending SIGKILL")
                self._signal(signal.SIGKILL)
                self.proc.wait(timeout=30)
        self.proc = None
        if self._log_file:
            self._log_file.close()
            self._log_file = None
        # Give the driver a moment to release GPU memory before the next launch.
        time.sleep(5)

    def _signal(self, sig: int) -> None:
        try:
            os.killpg(os.getpgid(self.proc.pid), sig)
        except (ProcessLookupError, PermissionError):
            pass

    def reset_prefix_cache(self) -> bool:
        """Best effort; needs VLLM_SERVER_DEV_MODE=1 on the server."""
        status, _ = http_request(f"{self.base_url}/reset_prefix_cache", method="POST", timeout=30)
        return status == 200

    def __enter__(self) -> "VLLMServer":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
