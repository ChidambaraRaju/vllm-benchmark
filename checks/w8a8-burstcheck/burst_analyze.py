"""Analyze checks/w8a8-burstcheck/*.json: are the slowest TTFTs the opening-burst requests?"""
import json
import sys

import numpy as np

for name, c in [("prefix_c32", 32), ("prefix_c64", 64), ("sharegpt_c64", 64)]:
    d = json.load(open(f"checks/w8a8-burstcheck/{name}.json"))
    st = np.array(d["start_times"]); tt = np.array(d["ttfts"]) * 1000  # ms
    order = np.argsort(st)
    st, tt = st[order] - st.min(), tt[order]
    n = len(tt)
    burst = np.arange(n) < c                      # the first c requests to start = the opening burst
    k = max(1, int(round(n * 0.01)))              # how many requests the P99 tail holds
    slowest = np.argsort(-tt)[:k]
    orig = json.load(open(f"results/w8a8/{name}.json"))
    print(f"\n=== {name} ({n} requests, {c} users) ===")
    print(f"  original run:   mean TTFT {orig['mean_ttft_ms']:.0f} ms, P99 {orig['p99_ttft_ms']:.0f} ms")
    print(f"  this run (all): mean TTFT {tt.mean():.0f} ms, P99 {np.percentile(tt, 99):.0f} ms")
    print(f"  burst (first {c}): mean {tt[burst].mean():.0f} ms, max {tt[burst].max():.0f} ms; "
          f"started within {st[c-1]*1000:.0f} ms of each other")
    print(f"  steady state (rest): mean {tt[~burst].mean():.0f} ms, P99 {np.percentile(tt[~burst], 99):.0f} ms, "
          f"max {tt[~burst].max():.0f} ms")
    print(f"  the {k} slowest requests: {sum(burst[i] for i in slowest)} of them are burst requests; "
          f"positions {sorted(int(i) for i in slowest)}")
    # TTFT over the run, in 10 time buckets
    edges = np.linspace(0, st.max() + 1e-9, 11)
    cells = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (st >= a) & (st < b)
        cells.append(f"{tt[m].mean():.0f}" if m.any() else "-")
    print(f"  mean TTFT by time slice of the run (10 slices): {' / '.join(cells)} ms")
