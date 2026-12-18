"""Per-decode-step kernel-time breakdown from decode-rank nsys traces (SQLite exports).

The capture holds several static decode batches separated by idle pauses (client.py with
--profile-all and --pause): the kernels are split at gaps longer than --gap seconds, and each
segment is one batch size, in the order of --batches. Decode steps per segment are counted from the
EP dispatch calls (MOE_LAYERS per step). Only the kernels of the main chain count: the streams that
run EP dispatch / combine or routed-expert kernels (work overlapped on other streams, the shared
expert, is left out; --all-streams keeps it). Per category, the kernel time per decode step is the segment's summed
kernel time divided by its steps, averaged over the given GPUs; the step time is the segment's
span divided by its steps.

    python3 inference-bench/analysis/decode_step_breakdown.py --batches 25 100 250 400 \
        --run nvl_hybrid=<exp>/trace_rank32.sqlite,<exp>/trace_rank40.sqlite \
        --run DeepEP=<exp>/trace_rank32.sqlite --out breakdown.csv
"""

import argparse
import csv
import re
import sqlite3
import statistics

MOE_LAYERS = 48  # Nemotron 3 Ultra

# (category, regex on the short kernel name); first match wins.
CATEGORIES = [
    # nvl_hybrid / nvls / nvl_a2a (Megatron and the vLLM plugin), DeepEP, FlashInfer's one-sided
    # all-to-all (vLLM; the sanitize kernel cleans the receive slots after the dispatch).
    ("EP dispatch", r"^_hybrid_dispatch_v_kernel$|^dispatch_impl$|^dispatch_copy_epilogue_impl$|"
                    r"^_fused_metadata_kernel$|^_a2a_dispatch|all_gatherv|^moeA2APrepareDispatchKernel|"
                    r"^moeA2ADispatchKernel|^moeA2ASanitizeExpertIdsKernel"),
    ("EP combine", r"^_hybrid_combine_v_kernel$|^combine_impl$|^combine_reduce_epilogue_impl$|"
                   r"^_a2a_combine|reduce_scatter_v_kernel|^moeA2APrepareCombineKernel|^moeA2ACombineKernel"),
    ("Routed experts", r"^bmm_|^routingIndices|^routingInit|^_finalize_kernel$|^finalizeKernel|"
                       r"^_pack_routing_kernel$|^_mask_routing_padding_kernel$|^_mask_packed_tail"),
    ("Router", r"^_sigmoid_topk_kernel$|topk"),
    ("TP communication", r"^_multimem_reduce_scatter_kernel$|^_multimem_all_gather_kernel$|nccl|"
                         r"[Aa]llreduce|AllReduce|all_reduce"),
    ("Attention", r"flash_attn|fmha|attention|BatchPrefill|BatchDecode|MergeStates"),
    ("Mamba", r"selective_scan|causal_conv1d|chunk_scan|chunk_state|state_passing|ssd|"
              r"_layer_norm_fwd"),
    ("Dense GEMMs", r"^nvjet|splitKreduce|gemm|cutlass(?!.*(attn|norm))"),
]
EP_DISPATCH_CALL = re.compile(r"^_hybrid_dispatch_v_kernel$|^dispatch_impl$|^_a2a_dispatch_v|"
                              r"^moeA2ADispatchKernel")


def category(name):
    for cat, pattern in CATEGORIES:
        if re.search(pattern, name):
            return cat
    return "Other"


def gpus(path):
    """The GPUs a trace holds (one per Megatron rank trace, four per vLLM node trace)."""
    c = sqlite3.connect(path)
    return [d for (d,) in c.execute("select distinct deviceId from CUPTI_ACTIVITY_KIND_KERNEL order by 1")]


# The main chain: streams running EP dispatch / combine or routed-expert kernels.
MAIN_CHAIN = re.compile("|".join(p for c, p in CATEGORIES if c in ("EP dispatch", "EP combine", "Routed experts")))


SHARED_EXPERT_ACT = "triton_poi_fused_pow_relu_0"  # the shared expert's squared ReLU, once per MoE layer
GEMM = re.compile(r"^nvjet|gemm|^cutlass")


def shared_expert_kernels(rows, names):
    """Indices of the shared expert's kernels. rows: (start, end, name_id, stream) of one GPU,
    sorted by stream then start. The routed experts fuse their activation into their GEMMs, so the
    squared-ReLU kernel is the shared expert's; on its stream the shared expert runs
    [all-gather] fc1 GEMM [split-K reduce] squared-ReLU fc2 GEMM [reduce-scatter]."""
    drop = set()
    n = len(rows)
    for i, (_, _, nid, stream) in enumerate(rows):
        if names[nid] != SHARED_EXPERT_ACT:
            continue
        drop.add(i)
        same = lambda j: 0 <= j < n and rows[j][3] == stream
        j = i - 1
        if same(j) and names[rows[j][2]] == "splitKreduce_kernel":  # fc1's split-K reduction
            drop.add(j)
            j -= 1
        if same(j) and GEMM.search(names[rows[j][2]]):  # fc1
            drop.add(j)
            j -= 1
            if same(j) and names[rows[j][2]] == "_multimem_all_gather_kernel":
                drop.add(j)
        j = i + 1
        if same(j) and GEMM.search(names[rows[j][2]]):  # fc2
            drop.add(j)
            j += 1
            if same(j) and names[rows[j][2]] == "splitKreduce_kernel":
                drop.add(j)
                j += 1
            if same(j) and names[rows[j][2]] == "_multimem_reduce_scatter_kernel":
                drop.add(j)
    return drop


def segments_without_shared_expert(path, gap_s, device):
    """As segments(), over every stream but without the shared expert's kernels (see
    shared_expert_kernels). Also returns the removed kernel time and anchors per segment."""
    c = sqlite3.connect(path)
    names = dict(c.execute("select id, value from StringIds"))
    rows = c.execute(
        "select start, end, shortName, streamId from CUPTI_ACTIVITY_KIND_KERNEL "
        f"where deviceId = {int(device)} order by streamId, start").fetchall()
    drop = shared_expert_kernels(rows, names)
    order = sorted(range(len(rows)), key=lambda i: rows[i][0])
    out, cur, last_end = [], None, None
    for i in order:
        start, end, nid, _ = rows[i]
        if cur is None or start - last_end > gap_s * 1e9:
            cur = {"t0": start, "t1": end, "cat": {}, "dispatch": 0, "removed": 0, "anchors": 0}
            out.append(cur)
        cur["t1"] = max(cur["t1"], end)
        last_end = end if last_end is None else max(last_end, end)
        name = names[nid]
        if EP_DISPATCH_CALL.search(name):
            cur["dispatch"] += 1
        if i in drop:
            cur["removed"] += end - start
            cur["anchors"] += name == SHARED_EXPERT_ACT
            continue
        cat = category(name)
        cur["cat"][cat] = cur["cat"].get(cat, 0) + (end - start)
    res = []
    for g in out:
        if g["dispatch"]:
            steps = g["dispatch"] / MOE_LAYERS
            cats = dict(g["cat"])
            cats["_removed_shared_expert"] = g["removed"]
            cats["_anchors_per_step_x1e6"] = g["anchors"] / steps * 1e6  # carried as ns-scaled
            res.append((g["t1"] - g["t0"], cats, steps))
    return res


def segments(path, gap_s, device=None, all_streams=False):
    """Per segment of one GPU: (span ns, {category: kernel ns}, decode steps).

    Only the kernels of the main chain count unless all_streams: the streams that run EP dispatch /
    combine or routed-expert kernels. Each CUDA graph runs on its own streams, the driver may spread
    the main chain over two of them, and DeepEP runs its dispatch and combine on a stream of its
    own; the remaining streams carry only work overlapped with the main chain (the shared expert).

    The aggregation runs in SQLite: a new segment starts where a kernel starts more than gap_s after
    the previous one ended, and kernel time is summed per segment, stream and kernel name."""
    c = sqlite3.connect(path)
    names = dict(c.execute("select id, value from StringIds"))
    dev = "" if device is None else f"where deviceId = {int(device)}"
    rows = c.execute(f"""
        with k as (
            select start, end, shortName, streamId,
                   case when start - lag(end) over (order by start) > {int(gap_s * 1e9)}
                        then 1 else 0 end as brk
            from CUPTI_ACTIVITY_KIND_KERNEL {dev}),
        s as (select *, sum(brk) over (order by start rows unbounded preceding) as seg from k)
        select seg, streamId, shortName, sum(end - start), count(*), min(start), max(end)
        from s group by seg, streamId, shortName""").fetchall()
    keep = None if all_streams else {
        stream for _, stream, name_id, *_ in rows if MAIN_CHAIN.search(names[name_id])}
    segs = {}
    for seg, stream, name_id, dur, cnt, t0, t1 in rows:
        g = segs.setdefault(seg, {"t0": t0, "t1": t1, "cat": {}, "dispatch": 0})
        g["t0"], g["t1"] = min(g["t0"], t0), max(g["t1"], t1)
        name = names[name_id]
        if EP_DISPATCH_CALL.search(name):
            g["dispatch"] += cnt
        if keep is not None and stream not in keep:
            continue
        cat = category(name)
        g["cat"][cat] = g["cat"].get(cat, 0) + dur
    return [(g["t1"] - g["t0"], g["cat"], g["dispatch"] / MOE_LAYERS)
            for _, g in sorted(segs.items()) if g["dispatch"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True,
                    help="name=trace.sqlite[,trace.sqlite...]; every GPU in each trace counts")
    ap.add_argument("--batches", type=int, nargs="+", required=True, help="batch size of each segment, in order")
    ap.add_argument("--gap", type=float, default=2.0, help="idle seconds that separate segments")
    ap.add_argument("--drop-shared-expert", action="store_true",
                    help="count every stream except the shared expert's kernels")
    ap.add_argument("--all-streams", action="store_true",
                    help="count the kernels of every stream, not only the main chain's")
    ap.add_argument("--out", default=None, help="CSV of the per-step breakdown")
    args = ap.parse_args()
    cats = [c for c, _ in CATEGORIES] + ["Other"]
    if args.drop_shared_expert:
        cats += ["_removed_shared_expert", "_anchors_per_step_x1e6"]
    table = []
    for spec in args.run:
        name, paths = spec.split("=", 1)
        # Every GPU of every trace (a vLLM node trace holds four).
        per_rank = [segments_without_shared_expert(p, args.gap, d) if args.drop_shared_expert
                    else segments(p, args.gap, d, args.all_streams)
                    for p in paths.split(",") for d in gpus(p)]
        for i, bs in enumerate(args.batches):
            segs = [r[i] for r in per_rank if len(r) > i]
            if not segs:
                continue
            steps = statistics.mean(s[2] for s in segs)
            row = {"run": name, "batch": bs, "steps": round(steps),
                   "step_ms": statistics.mean(s[0] / s[2] for s in segs) / 1e6}
            for cat in cats:
                row[cat] = statistics.mean(s[1].get(cat, 0) / s[2] for s in segs) / 1e6
            table.append(row)
        print(f"{name}: segments per rank {[len(r) for r in per_rank]}")
    hdr = f"{'run':12s} {'batch':>5s} {'steps':>5s} {'step':>6s} " + " ".join(f"{c[:11]:>11s}" for c in cats)
    print(hdr)
    for r in table:
        print(f"{r['run']:12s} {r['batch']:5d} {r['steps']:5d} {r['step_ms']:6.2f} "
              + " ".join(f"{r[c]:11.3f}" for c in cats))
    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["run", "batch", "steps", "step_ms"] + cats)
            w.writeheader()
            for r in table:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
        print("wrote", args.out)


if __name__ == "__main__":
    main()
