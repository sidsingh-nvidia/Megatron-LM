"""Per-level summary of a CLIENT=swe_ramp run (or any ramp_agents.sh output) from the harness's
per-call records (<ramp>/w<N>/osb_*/shard-*/calls.jsonl).

Per level: calls, failed calls (no output), output tok/s over the level's span of calls, TTFT and
TPOT p50 / p90 (TTFT: request start -> first output chunk; TPOT: decode time / (output tokens - 1)),
mean input tokens per call, and the prefix-cache hit rate (cached / input tokens) the server
reported per call.

    python3 inference-bench/analysis/swe_ramp_summary.py <exp dir> [<exp dir> ...]
"""

import glob
import json
import os
import sys


def pct(values, q):
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def level_stats(level_dir):
    recs = []
    for path in glob.glob(os.path.join(level_dir, "osb_*", "shard-*", "calls.jsonl")):
        with open(path) as f:
            recs += [json.loads(line) for line in f if line.strip()]
    ok = [r for r in recs if (r.get("tokens_out") or 0) > 0 and r.get("t_first") is not None]
    if not ok:
        return dict(calls=len(recs), failed=len(recs))
    span = max(r["t_end"] for r in ok) - min(r["t_start"] for r in ok)
    ttft = [(r["t_first"] - r["t_start"]) * 1e3 for r in ok]
    tpot = [(r["t_end"] - r["t_first"]) * 1e3 / (r["tokens_out"] - 1) for r in ok if r["tokens_out"] > 1]
    tin = sum(r.get("tokens_in") or 0 for r in ok)
    cached = [r.get("cached_tokens") for r in ok]
    return dict(
        calls=len(recs),
        failed=len(recs) - len(ok),
        out_tok_s=sum(r["tokens_out"] for r in ok) / span if span > 0 else float("nan"),
        ttft_p50=pct(ttft, 0.5), ttft_p90=pct(ttft, 0.9),
        tpot_p50=pct(tpot, 0.5), tpot_p90=pct(tpot, 0.9),
        isl=tin / len(ok),
        hit=(sum(c or 0 for c in cached) / tin) if tin and any(c is not None for c in cached) else None,
    )


def main():
    for exp in sys.argv[1:]:
        print(f"## {exp}")
        print(f"{'level':>6} {'calls':>6} {'fail':>5} {'out tok/s':>10} {'TTFT p50/p90 ms':>17} "
              f"{'TPOT p50/p90 ms':>16} {'ISL':>7} {'hit':>5}")
        levels = sorted(glob.glob(os.path.join(exp, "ramp", "w*")), key=lambda d: int(d.rsplit("w", 1)[1]))
        for level in levels:
            s = level_stats(level)
            name = os.path.basename(level)
            if "out_tok_s" not in s:
                print(f"{name:>6} {s['calls']:>6} {s['failed']:>5}   (no successful calls)")
                continue
            hit = f"{s['hit']:.0%}" if s["hit"] is not None else "-"
            print(f"{name:>6} {s['calls']:>6} {s['failed']:>5} {s['out_tok_s']:>10.0f} "
                  f"{s['ttft_p50']:>8.0f}/{s['ttft_p90']:<8.0f} {s['tpot_p50']:>7.1f}/{s['tpot_p90']:<8.1f} "
                  f"{s['isl']:>7.0f} {hit:>5}")


if __name__ == "__main__":
    main()
