"""Closed-loop parameters of an agentic ramp, per level: N, X, R, Z and W.

Each agent loops: call the server (response time R) -> run the tool in its sandbox (Z) -> next
call. With N agents and call throughput X (calls/s), Little's law gives N = X (Z + R), so
Z = N / X - R without needing per-agent call sequences. W is the prompt tokens the prefill pool
computes per call (cache misses): computed tokens from the server's /metrics counters
(step_mix.jsonl) over the same span, divided by the calls in it.

The first --skip-s seconds of each level (cold start) are dropped. Call times come from the
harness's calls.jsonl (one clock per level); step_mix windows are aligned by their elapsed time
since the level started, so the two spans match to within one window.

    python3 inference-bench/analysis/closed_loop_params.py <ramp dir> [<ramp dir> ...]
"""

import argparse
import glob
import json
import os
import statistics


def level_params(d, agents, skip_s):
    calls = [json.loads(line) for p in glob.glob(os.path.join(d, "osb_*", "shard-*", "calls.jsonl"))
             for line in open(p)]
    calls = [c for c in calls if c.get("t_end") and c.get("tokens_out")]
    if not calls:
        return None
    t0 = min(c["t_start"] for c in calls)
    rows = [json.loads(line) for line in open(os.path.join(d, "step_mix.jsonl"))]
    peak = max(r["running"] + r["waiting"] for r in rows)
    # Windows after the cold start while the level is active (drain dropped).
    elapsed, windows = 0.0, []
    for r in rows:
        start, elapsed = elapsed, elapsed + r["seconds"]
        if start >= skip_s and r["running"] + r["waiting"] >= 0.5 * peak:
            windows.append((start, elapsed, r))
    if not windows:
        return None
    lo, hi = windows[0][0], windows[-1][1]
    span = [c for c in calls if lo <= c["t_end"] - t0 < hi]
    if not span:
        return None
    x = len(span) / (hi - lo)
    resp = [c["t_end"] - c["t_start"] for c in span]
    ttft = [c["t_first"] - c["t_start"] for c in span if c.get("t_first")]
    r_mean = statistics.mean(resp)
    computed = sum(w["prompt_tokens_computed"] for _, _, w in windows)
    cached = sum(w["prompt_tokens_cached"] for _, _, w in windows)
    return {
        "agents": agents, "minutes": (hi - lo) / 60, "calls_s": x,
        "R_s": r_mean, "R_p50_s": statistics.median(resp),
        "TTFT_s": statistics.mean(ttft) if ttft else float("nan"),
        "Z_s": agents / x - r_mean,
        "W_tok": computed / len(span), "prompt_tok": statistics.mean(c["tokens_in"] for c in span),
        "hit_pct": 100 * cached / (cached + computed) if cached + computed else float("nan"),
        "computed_ktok_s": computed / (hi - lo) / 1e3,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ramps", nargs="+")
    ap.add_argument("--skip-s", type=float, default=60.0, help="cold-start seconds to drop per level")
    args = ap.parse_args()
    print(f"{'agents':>9} {'min':>4} {'calls/s':>8} {'R mean':>7} {'R p50':>6} {'TTFT':>6} {'Z':>6} "
          f"{'W tok/call':>10} {'prompt/call':>11} {'hit%':>5} {'computed k/s':>12}")
    for k, ramp in enumerate(args.ramps, 1):
        for d in sorted(glob.glob(os.path.join(ramp, "w*")), key=lambda p: int(os.path.basename(p)[1:])):
            agents = int(os.path.basename(d)[1:])
            p = level_params(d, agents, args.skip_s)
            if not p:
                continue
            print(f"{agents:>6} #{k} {p['minutes']:>4.1f} {p['calls_s']:>8.1f} {p['R_s']:>6.2f}s "
                  f"{p['R_p50_s']:>5.2f}s {p['TTFT_s']:>5.2f}s {p['Z_s']:>5.2f}s {p['W_tok']:>10.0f} "
                  f"{p['prompt_tok']:>11.0f} {p['hit_pct']:>5.1f} {p['computed_ktok_s']:>12.1f}")


if __name__ == "__main__":
    main()
