"""Per-call metric math and reports shared by bench_live.py (single process) and the
multi-process parent in bench_live_opensandbox.py, so both report identical numbers.

A call record is a dict with t_start, t_end, tokens_in, tokens_out, cached_tokens and,
when streamed, t_first and itl (array of gaps between output chunks). Times are
time.monotonic() seconds, which is shared by all processes on one node.
"""

import json
from array import array

import numpy as np

PCTS = (50, 90, 99, 100)
STAT_NAMES = ("mean", *(f"p{p}" for p in PCTS))
# (key, label, unit, scale from seconds)
METRICS = (
    ("latency", "E2E latency", "s", 1),
    ("ttft", "TTFT", "ms", 1000),
    ("tpot", "TPOT", "ms", 1000),
    ("itl", "ITL", "ms", 1000),
)
COUNTERS = ("tok_s", "calls", "tokens_out", "cache_hit_pct", "cumulative_tok_out",
            "cumulative_tok_in", "cumulative_calls", "cumulative_cached_tokens")


def define_wandb_metrics(wandb):
    wandb.define_metric("elapsed_s")
    for name in COUNTERS:
        wandb.define_metric(name, step_metric="elapsed_s")
    for key, _, unit, _ in METRICS:
        for stat in STAT_NAMES:
            wandb.define_metric(f"{stat}_{key}_{unit}", step_metric="elapsed_s")


def to_json(call):
    out = {k: v for k, v in call.items() if k != "itl"}
    if "itl" in call:
        out["itl"] = [round(x, 6) for x in call["itl"]]
    return json.dumps(out)


def from_json(line):
    call = json.loads(line)
    if "itl" in call:
        call["itl"] = array("f", call["itl"])
    return call


def tpot(c):
    """Seconds per output token. Streamed: decode only, (end - first token) / (tokens - 1).
    Not streamed: end-to-end latency / tokens. None when undefined."""
    if "t_first" in c:
        if c["tokens_out"] < 2:
            return None
        return (c["t_end"] - c["t_first"]) / (c["tokens_out"] - 1)
    if c["tokens_out"] < 1:
        return None
    return (c["t_end"] - c["t_start"]) / c["tokens_out"]


def values(calls, key):
    """Samples of a metric in seconds: one per call, except ITL (one per output-chunk gap)."""
    if key == "latency":
        vals = [c["t_end"] - c["t_start"] for c in calls]
    elif key == "ttft":
        vals = [c["t_first"] - c["t_start"] for c in calls if "t_first" in c]
    elif key == "tpot":
        vals = [t for c in calls if (t := tpot(c)) is not None]
    else:
        arrays = [np.frombuffer(c["itl"], dtype=np.float32) for c in calls if len(c.get("itl", ()))]
        return np.concatenate(arrays) if arrays else np.empty(0)
    return np.asarray(vals, dtype=np.float64)


def stats(vals, scale):
    """mean and nearest-rank percentiles, scaled; None when there are no samples."""
    if len(vals) == 0:
        return None
    pcts = np.percentile(vals, PCTS, method="inverted_cdf")
    return {"mean": float(vals.mean()) * scale,
            **{f"p{p}": float(v) * scale for p, v in zip(PCTS, pcts)}}


def fmt(v, unit):
    return f"{v:.2f}" if unit == "s" else f"{v:.1f}"


def window_report(window, all_calls, bucket_s, elapsed):
    """Stats for the calls that ended in the last bucket: (wandb log dict, printable text)."""
    tok_out = sum(c["tokens_out"]    for c in window)
    tok_in  = sum(c["tokens_in"]     for c in window)
    cached  = sum(c["cached_tokens"] for c in window)
    tput = tok_out / bucket_s
    cache_hit_pct = 100.0 * cached / tok_in if tok_in > 0 else 0.0
    log = {"tok_s": tput, "calls": len(window), "tokens_out": tok_out,
           "cache_hit_pct": cache_hit_pct,
           "cumulative_tok_out":       sum(c["tokens_out"]    for c in all_calls),
           "cumulative_tok_in":        sum(c["tokens_in"]     for c in all_calls),
           "cumulative_calls":         len(all_calls),
           "cumulative_cached_tokens": sum(c["cached_tokens"] for c in all_calls)}
    lines = [f"[bucket +{elapsed}s] tok/s={tput:.1f}  calls={len(window)}  "
             f"cache_hit={cache_hit_pct:.1f}%  total_calls={len(all_calls)}"]
    for key, label, unit, scale in METRICS:
        st = stats(values(window, key), scale)
        if st is None:
            continue
        log.update({f"{stat}_{key}_{unit}": v for stat, v in st.items()})
        lines.append(f"    {label + ' (' + unit + ')':<17} " +
                     "  ".join(f"{stat}={fmt(v, unit)}" for stat, v in st.items()))
    log["elapsed_s"] = elapsed
    return log, "\n".join(lines)


def final_report(raw_calls, bucket_s, stream):
    """Print full-run and per-bucket tables; return the full-run summary dict (or None)."""
    # Normalize to wall clock from first call
    t0_global = min(c["t_start"] for c in raw_calls)
    calls = [{**c,
              "t_start": c["t_start"] - t0_global,
              "t_end":   c["t_end"]   - t0_global,
              **({"t_first": c["t_first"] - t0_global} if "t_first" in c else {})} for c in raw_calls]
    total_wall = max(c["t_end"] for c in calls)

    n = len(calls)
    tok_out = sum(c["tokens_out"] for c in calls)
    tok_in  = sum(c["tokens_in"]  for c in calls)
    win_start = min(c["t_start"] for c in calls)
    win_end   = max(c["t_end"]   for c in calls)
    wall = win_end - win_start
    tput = tok_out / wall if wall > 0 else 0

    print("\n=== Full run ===")
    print(f"Calls          : {n}")
    print(f"Tokens in      : {tok_in}")
    print(f"Tokens out     : {tok_out}")
    print(f"Window         : {win_start:.1f}s – {win_end:.1f}s  ({wall:.1f}s)")
    print(f"Throughput     : {tput:.1f} tok/s")
    print(f"Streaming      : {'on' if stream else 'off (TPOT = latency / tokens, includes prefill)'}")
    print()
    print(f"{'Metric':<17} | {'Samples':>8} | " + " | ".join(f"{s.upper():>9}" for s in STAT_NAMES))
    print("-" * 80)
    summary = {"throughput_tok_s": tput}
    for key, mlabel, unit, scale in METRICS:
        vals = values(calls, key)
        st = stats(vals, scale)
        if st is None:
            continue
        summary.update({f"{stat}_{key}_{unit}": v for stat, v in st.items()})
        print(f"{mlabel + ' (' + unit + ')':<17} | {len(vals):>8} | " +
              " | ".join(f"{fmt(st[s], unit):>9}" for s in STAT_NAMES))

    # Temporal buckets (printed tables)
    n_buckets = int(total_wall / bucket_s) + 1
    bucket_label = f"{bucket_s//60}m" if bucket_s % 60 == 0 else f"{bucket_s}s"
    buckets = []
    for b in range(n_buckets):
        t_lo = b * bucket_s
        t_hi = t_lo + bucket_s
        bucket = [c for c in calls if t_lo <= c["t_end"] < t_hi]
        if bucket:
            label = (f"{t_lo//60:.0f}m – {t_hi//60:.0f}m" if bucket_s % 60 == 0
                     else f"{t_lo:.0f}s – {t_hi:.0f}s")
            buckets.append((label, bucket))

    print(f"\n=== Throughput by {bucket_label} window ===")
    print(f"{'Window':>20} | {'Calls':>6} | {'Tok out':>8} | {'Tok/s':>8}")
    print("-" * 52)
    for label, bucket in buckets:
        b_tok_out = sum(c["tokens_out"] for c in bucket)
        print(f"{label:>20} | {len(bucket):>6} | {b_tok_out:>8} | {b_tok_out / bucket_s:>8.1f}")

    for key, mlabel, unit, scale in METRICS:
        rows = [(label, stats(values(bucket, key), scale)) for label, bucket in buckets]
        if all(st is None for _, st in rows):
            continue
        print(f"\n=== {mlabel} ({unit}) by {bucket_label} window ===")
        print(f"{'Window':>20} | " + " | ".join(f"{s.upper():>9}" for s in STAT_NAMES))
        print("-" * 80)
        for label, st in rows:
            cells = [f"{fmt(st[s], unit):>9}" if st else f"{'—':>9}" for s in STAT_NAMES]
            print(f"{label:>20} | " + " | ".join(cells))
    return summary
