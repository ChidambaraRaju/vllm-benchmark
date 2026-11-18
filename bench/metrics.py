"""Poll the vLLM Prometheus /metrics endpoint during a run.

`vllm bench serve` measures the client side (TTFT, TPOT, throughput). This sampler adds
the server's view: KV-cache usage, running/waiting queue depth, preemptions, prefix-cache hits.
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

from .http_util import http_request

# Metric names differ across vLLM versions; anything missing is skipped.
GAUGES = [
    "vllm:kv_cache_usage_perc",       # current name (0..1)
    "vllm:gpu_cache_usage_perc",      # older name
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
]
COUNTERS = [
    "vllm:num_preemptions_total",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
]
_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)")


def parse_prometheus(text: str, names: set[str]) -> dict[str, float]:
    """Sum each wanted metric over all its label sets."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m or m.group(1) not in names:
            continue
        try:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
        except ValueError:
            pass
    return out


class MetricsSampler(threading.Thread):
    def __init__(self, base_url: str, out_path: Path, interval_s: float = 1.0):
        super().__init__(daemon=True)
        self.url = f"{base_url}/metrics"
        self.out_path = out_path
        self.interval_s = interval_s
        self.samples: list[dict] = []
        self._stop_evt = threading.Event()
        self._names = set(GAUGES) | set(COUNTERS)

    def scrape(self) -> dict[str, float] | None:
        status, body = http_request(self.url, timeout=5)
        return parse_prometheus(body, self._names) if status == 200 else None

    def run(self) -> None:
        t0 = time.monotonic()
        while not self._stop_evt.is_set():
            values = self.scrape()
            if values is not None:
                self.samples.append({"t": round(time.monotonic() - t0, 2), **values})
            self._stop_evt.wait(self.interval_s)

    def stop(self) -> dict:
        self._stop_evt.set()
        self.join(timeout=10)
        final = self.scrape()  # make sure counter deltas include the end of the run
        if final is not None:
            self.samples.append({"t": None, **final})
        with open(self.out_path, "w", encoding="utf-8") as f:
            for s in self.samples:
                f.write(json.dumps(s) + "\n")
        return self.summary()

    def summary(self) -> dict:
        if not self.samples:
            return {}
        s: dict = {"num_samples": len(self.samples)}
        for g in GAUGES:
            vals = [x[g] for x in self.samples if g in x]
            if vals:
                key = g.split(":")[1]
                s[f"{key}_max"] = max(vals)
                s[f"{key}_mean"] = sum(vals) / len(vals)
        for c in COUNTERS:
            vals = [x[c] for x in self.samples if c in x]
            if vals:
                s[f"{c.split(':')[1]}_delta"] = vals[-1] - vals[0]
        q = s.get("prefix_cache_queries_total_delta")
        if q:
            s["prefix_cache_hit_rate"] = s.get("prefix_cache_hits_total_delta", 0.0) / q
        return s
