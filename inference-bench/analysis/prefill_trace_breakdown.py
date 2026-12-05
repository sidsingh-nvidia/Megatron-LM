"""Per-step GPU time breakdown of prefill forward passes from nsys sqlite exports.

For each trace, takes the `forward_pass` NVTX ranges (dropping the first, warmup-like one), maps
every kernel launched inside a range to it (launch API call -> kernel via correlationId) and sums
kernel time per category. Also reports each step's GPU span (first kernel start to last kernel
end) and idle time (span minus the union of kernel intervals).

Export a trace first (in a container with nsys):
    nsys export --type sqlite -o trace_rank0.sqlite trace_rank0.nsys-rep

    python3 inference-bench/analysis/prefill_trace_breakdown.py label=path.sqlite [label=path ...]
"""

import collections
import sqlite3
import sys

MAMBA = ("chunk_scan", "state_passing", "causal_conv1d", "chunk_state", "bmm_chunk",
         "chunk_cumsum", "_layer_norm_fwd")
CATEGORIES = ["MoE routed experts", "EP dispatch + combine", "dense GEMMs",
              "TP collectives (SP AG/RS)", "Mamba SSD / conv", "attention", "NCCL", "other"]


def category(name):
    low = name.lower()
    if name.startswith(("_multimem_all_gatherv", "_multimem_reduce_scatter_v", "_a2a_", "a2a_")) \
            or "a2a" in low or name == "_fused_metadata_kernel":
        return "EP dispatch + combine"
    if name.startswith(("_multimem_reduce_scatter_kernel", "_multimem_all_gather_kernel")):
        return "TP collectives (SP AG/RS)"
    if name.startswith("nccl"):
        return "NCCL"
    if name.startswith("bmm_") or name in ("_finalize_kernel", "_pack_routing_kernel") \
            or "routingindices" in low or "routinginit" in low or "moe" in low:
        return "MoE routed experts"
    if name.startswith("nvjet") or "cublas" in low or "gemm" in low:
        return "dense GEMMs"
    if ("flash" in low and "attn" in low) or name == "_append_kv_cache_kernel":
        return "attention"
    if any(k in name for k in MAMBA):
        return "Mamba SSD / conv"
    return "other"


def breakdown(path):
    c = sqlite3.connect(path)
    steps = c.execute("select start, end from NVTX_EVENTS where text = 'forward_pass' "
                      "order by start").fetchall()[1:]
    query = ("select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k "
             "join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId = k.correlationId "
             "join StringIds s on s.id = k.shortName where r.start >= ? and r.start <= ?")
    per_cat, spans, idles = collections.Counter(), [], []
    for s, e in steps:
        kernels = c.execute(query, (s, e)).fetchall()
        if not kernels:
            continue
        span = max(k[1] for k in kernels) - min(k[0] for k in kernels)
        busy, (cs, ce) = 0, sorted((k[0], k[1]) for k in kernels)[0]
        for a, b in sorted((k[0], k[1]) for k in kernels)[1:]:
            if a > ce:
                busy, cs, ce = busy + ce - cs, a, b
            else:
                ce = max(ce, b)
        busy += ce - cs
        spans.append(span)
        idles.append(span - busy)
        for a, b, name in kernels:
            per_cat[category(name)] += b - a
    n = max(1, len(spans))
    return {"steps": len(spans), "span": sum(spans) / n / 1e6, "idle": sum(idles) / n / 1e6,
            **{k: per_cat[k] / n / 1e6 for k in CATEGORIES}}


def main():
    runs = [arg.split("=", 1) for arg in sys.argv[1:]]
    if not runs:
        sys.exit(__doc__)
    results = [(label, breakdown(path)) for label, path in runs]
    width = max(12, *(len(label) for label, _ in results))
    print(f"{'ms per step':<28}" + "".join(f"{label:>{width + 2}}" for label, _ in results))
    for key in CATEGORIES + ["idle", "span", "steps"]:
        name = {"span": "GPU span per step", "idle": "GPU idle", "steps": "steps averaged"}.get(key, key)
        print(f"{name:<28}" + "".join(
            f"{r[key]:>{width + 2}.1f}" if key != "steps" else f"{r[key]:>{width + 2}d}"
            for _, r in results))


if __name__ == "__main__":
    main()
