"""Load server/sweep YAML configs and expand a sweep into individual benchmark points."""
from __future__ import annotations

import copy
import json
import math
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

SMOKE_NUM_PROMPTS = 4
SMOKE_MAX_INPUT = 256
SMOKE_MAX_OUTPUT = 64


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_yaml(path: str | Path) -> dict:
    with open(resolve_path(path), encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def to_cli_flags(args: dict[str, Any]) -> list[str]:
    """Convert {'max-model-len': 16384, 'enforce-eager': True} to CLI flags.

    value -> --key value | True -> --key | False/None -> omitted
    dict -> --key '<json>' | list -> --key a b c  (one flag, nargs-style)
    """
    out: list[str] = []
    for key, value in args.items():
        if value is None or value is False:
            continue
        flag = f"--{key}"
        if value is True:
            out.append(flag)
        elif isinstance(value, dict):
            out += [flag, json.dumps(value)]
        elif isinstance(value, (list, tuple)):
            out += [flag, *(json.dumps(v) if isinstance(v, dict) else str(v) for v in value)]
        else:
            out += [flag, str(value)]
    return out


# --------------------------------------------------------------------------- server

@dataclass
class ServerConfig:
    name: str
    model: str
    host: str = "127.0.0.1"
    port: int = 8000
    args: dict = field(default_factory=dict)
    env: dict = field(default_factory=dict)
    startup_timeout_s: int = 900

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def serve_cmd(self) -> list[str]:
        return ["vllm", "serve", self.model, "--host", self.host, "--port", str(self.port),
                *to_cli_flags(self.args)]

    def to_dict(self) -> dict:
        return {"name": self.name, "model": self.model, "args": self.args, "env": self.env,
                "cmd": self.serve_cmd()}


def load_server(spec: str | dict) -> ServerConfig:
    """`spec` is a config path, or {config, name?, model?, overrides?, env?}.

    An override value of null removes that arg from the base config.
    """
    if isinstance(spec, str):
        spec = {"config": spec}
    base = load_yaml(spec["config"])
    args = dict(base.get("args") or {})
    for key, value in (spec.get("overrides") or {}).items():
        if value is None:
            args.pop(key, None)
        else:
            args[key] = value
    env = {**(base.get("env") or {}), **(spec.get("env") or {})}
    return ServerConfig(
        name=spec.get("name", base["name"]),
        model=spec.get("model", base["model"]),
        host=base.get("host", "127.0.0.1"),
        port=int(base.get("port", 8000)),
        args=args,
        env={k: str(v) for k, v in env.items()},
        startup_timeout_s=int(base.get("startup_timeout_s", 900)),
    )


# --------------------------------------------------------------------------- points

@dataclass
class Point:
    server: ServerConfig
    experiment: str
    workload_name: str
    workload: dict
    num_prompts: int
    repeat: int
    concurrency: int | None = None
    request_rate: float | None = None

    @property
    def load_label(self) -> str:
        if self.concurrency is not None:
            return f"c{self.concurrency}"
        return f"rps{self.request_rate:g}"

    @property
    def run_id(self) -> str:
        return f"{self.experiment}__{self.workload_name}__{self.load_label}__r{self.repeat}"

    @property
    def seed(self) -> int:
        # Deterministic per run_id: every point gets different random prompts (so prefix caching
        # can't help across points), but the same point gets identical prompts across servers,
        # which keeps Phase 2/3 comparisons fair.
        return zlib.crc32(self.run_id.encode()) % (2**31)

    def describe(self) -> dict:
        return {
            "run_id": self.run_id, "server": self.server.name, "experiment": self.experiment,
            "workload": self.workload_name, "workload_spec": self.workload,
            "concurrency": self.concurrency, "request_rate": self.request_rate,
            "num_prompts": self.num_prompts, "repeat": self.repeat, "seed": self.seed,
        }


@dataclass
class Sweep:
    name: str
    servers: list[ServerConfig]
    points: list[Point]
    defaults: dict
    estimate: dict
    smoke: bool


def compute_num_prompts(rule: int | dict, concurrency: int | None, rate: float | None) -> int:
    if isinstance(rule, int):
        return rule
    n = int(rule.get("min", 1))
    if concurrency is not None:
        n = max(n, int(rule.get("per_concurrency", 4)) * concurrency)
    if rate is not None:
        n = max(n, math.ceil(rate * float(rule.get("per_rate_seconds", 120))))
    if "max" in rule:
        n = min(n, int(rule["max"]))
    return n


def _shrink_for_smoke(w: dict) -> dict:
    w = copy.deepcopy(w)
    if "input_len" in w:
        w["input_len"] = min(int(w["input_len"]), SMOKE_MAX_INPUT)
    if "output_len" in w:
        w["output_len"] = min(int(w["output_len"]), SMOKE_MAX_OUTPUT)
    return w


def load_sweep(path: str | Path, smoke: bool = False) -> Sweep:
    cfg = load_yaml(path)
    defaults = cfg.get("defaults") or {}
    workloads = cfg["workloads"]
    servers = [load_server(s) for s in cfg["servers"]]

    names = [s.name for s in servers]
    if len(set(names)) != len(names):
        raise ValueError(f"server names must be unique, got {names}")

    points: list[Point] = []
    for server in servers:
        for exp in cfg["experiments"]:
            loads = [("c", int(c)) for c in exp.get("concurrency", [])]
            loads += [("rps", float(r)) for r in exp.get("request_rate", [])]
            if not loads:
                raise ValueError(f"experiment {exp['name']!r} needs `concurrency` or `request_rate`")
            repeats = int(exp.get("repeats", 1))
            rule = exp.get("num_prompts", defaults.get("num_prompts", 100))
            if smoke:
                loads, repeats = loads[:1], 1

            for wname in exp["workloads"]:
                if wname not in workloads:
                    raise ValueError(f"experiment {exp['name']!r} uses unknown workload {wname!r}")
                w = _shrink_for_smoke(workloads[wname]) if smoke else copy.deepcopy(workloads[wname])
                for kind, value in loads:
                    conc = value if kind == "c" else None
                    rate = value if kind == "rps" else None
                    n = SMOKE_NUM_PROMPTS if smoke else compute_num_prompts(rule, conc, rate)
                    for r in range(repeats):
                        points.append(Point(server, exp["name"], wname, w, n, r, conc, rate))

    seen: set[tuple[str, str]] = set()
    for p in points:
        key = (p.server.name, p.run_id)
        if key in seen:
            raise ValueError(f"duplicate point {key}")
        seen.add(key)

    return Sweep(cfg["name"] + ("-smoke" if smoke else ""), servers, points, defaults,
                 cfg.get("estimate") or {}, smoke)


# --------------------------------------------------------------------------- estimate

def estimate_point_seconds(p: Point, est: dict) -> float:
    """Very rough wall-clock estimate, used only by --dry-run planning."""
    tok_s = float(est.get("single_stream_decode_tok_s", 80))
    slowdown = float(est.get("batch64_step_slowdown", 2.0))
    prefill_tok_s = float(est.get("prefill_tok_s", 10000))

    w = p.workload
    if w.get("dataset") == "random":
        in_len, out_len = int(w["input_len"]), int(w["output_len"])
    else:
        in_len = int(est.get("real_input_len", 200))
        out_len = int(w.get("output_len", 1024) * float(est.get("real_output_fraction", 0.6)))

    def request_latency(c: int) -> float:
        step = (1.0 / tok_s) * (1 + (slowdown - 1) * (min(c, 64) - 1) / 63)
        return in_len * c / prefill_tok_s + out_len * step

    if p.concurrency is not None:
        waves = math.ceil(p.num_prompts / p.concurrency)
        return waves * request_latency(p.concurrency)
    # Open loop: arrival window plus one in-flight request latency at the tail.
    return p.num_prompts / p.request_rate + request_latency(8)
