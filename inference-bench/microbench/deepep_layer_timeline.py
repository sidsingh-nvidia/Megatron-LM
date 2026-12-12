"""Measured per-layer timeline of DeepEP's dispatch + combine, every kernel and every gap.

Like deepep_phase_timeline.py, this compiles DeepEP's kernels from an instrumented copy of its
JIT headers (deep_ep._C.init_jit; the installed package is untouched), but every boundary is a
measurement rather than a remainder:

  * every layer of the CUDA graph is recorded: each CTA's thread 0 takes an instance index from a
    per-kernel counter at entry (instances of one kernel never overlap), so stamps land in
    [kernel][phase][instance][CTA];
  * a kernel's end is the last warp of its last CTA: at exit every warp's lane 0 atomicMax-es
    %globaltimer into the CTA's exit slot (a destructor, so every return path is covered);
  * a kernel's start is its first CTA's first instruction.

Per layer l (instances 1 .. L-2, so every layer has a previous and a next one):
  D, Dcopy, C, Creduce          kernel spans [first CTA start, last warp end]
  D phases                      prologue barrier | work (notify / data warps) | end barrier | tail
  Dcopy, Creduce                PDL wait (CTAs launched early, waiting for the previous kernel)
                                | work after the wait
  gaps                          D end -> Dcopy past its PDL wait; Dcopy end -> C start;
                                C end -> Creduce past its PDL wait; Creduce(l) end -> D(l+1) start
and a closure check: the sum of spans and gaps of one layer against replay time / L.

--plain runs the same graph from the installed (uninstrumented) DeepEP and reports only replay /
L, to measure what the probes themselves cost.

    python3 inference-bench/microbench/deepep_layer_timeline.py --tokens 8 256 --layers 16
"""

import argparse
import os
import re
import shutil
import statistics

import deep_ep  # noqa: F401  (import before NCCL init: DeepEP's duplicate-NCCL check)
import torch
import torch.distributed as dist

K, P, L_MAX, S_MAX = 4, 8, 32, 256  # kernels, phases, layer instances, CTAs
D, DCOPY, C, CRED = 0, 1, 2, 3
ENTRY, EXIT = 0, 7
EXPERTS, TOPK, HIDDEN = 512, 22, 2048

STAMP_HEADER = r"""
#pragma once
// Measurement-only stamps (deepep_layer_timeline.py).
#define EPI_BASE (reinterpret_cast<unsigned long long*>({addr}ull))
#define EPI_K {K}
#define EPI_P {P}
#define EPI_L {L}
#define EPI_S {S}
__device__ __forceinline__ unsigned long long epi_now() {{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}}
__device__ __forceinline__ unsigned int* epi_counter(int k) {{
    return reinterpret_cast<unsigned int*>(EPI_BASE + EPI_K * EPI_P * EPI_L * EPI_S) + k;
}}
__device__ __forceinline__ unsigned int* epi_instance(int k) {{
    return reinterpret_cast<unsigned int*>(EPI_BASE + EPI_K * EPI_P * EPI_L * EPI_S) + 8 + k * EPI_S + blockIdx.x;
}}
__device__ __forceinline__ unsigned long long* epi_slot(int k, int p, unsigned int inst) {{
    return EPI_BASE + ((k * EPI_P + p) * EPI_L + inst) * EPI_S + blockIdx.x;
}}
__device__ __forceinline__ unsigned int epi_inst(int k) {{
    return *reinterpret_cast<volatile unsigned int*>(epi_instance(k));
}}
// First statement of a kernel: entry stamp and this CTA's instance index (published to the CTA).
__device__ __forceinline__ void ep_instr_enter(int k) {{
    if (threadIdx.x == 0) {{
        const auto t = epi_now();
        const unsigned int inst = (atomicAdd(epi_counter(k), 1u) / gridDim.x) % EPI_L;
        *epi_instance(k) = inst;
        *epi_slot(k, 0, inst) = t;
        __threadfence_block();
    }}
    __syncthreads();
}}
__device__ __forceinline__ void ep_instr_stamp(int k, int p) {{
    if (threadIdx.x == 0) *epi_slot(k, p, epi_inst(k)) = epi_now();
}}
__device__ __forceinline__ void ep_instr_stamp_lane(int k, int p) {{
    *epi_slot(k, p, epi_inst(k)) = epi_now();
}}
// Every warp's lane 0 on exit: the CTA's slot ends up holding its last warp's exit time.
struct EpInstrExit {{
    int k;
    __device__ __forceinline__ explicit EpInstrExit(int k_) : k(k_) {{}}
    __device__ __forceinline__ ~EpInstrExit() {{
        if ((threadIdx.x & 31) == 0) atomicMax(epi_slot(k, {EXIT}, epi_inst(k)), epi_now());
    }}
}};
"""


def patch(root, addr):
    """Insert the stamps into the copied headers; every anchor must match exactly once."""
    inc = os.path.join(root, "include", "deep_ep")
    with open(os.path.join(inc, "common", "ep_instr.cuh"), "w") as f:
        f.write(STAMP_HEADER.format(addr=hex(addr), K=K, P=P, L=L_MAX, S=S_MAX, EXIT=EXIT))

    def edit(rel, subs):
        path = os.path.join(inc, rel)
        s = open(path).read()
        s = s.replace("#pragma once\n", "#pragma once\n#include <deep_ep/common/ep_instr.cuh>\n", 1)
        for pat, rep in subs:
            n = len(re.findall(pat, s))
            assert n == 1, (rel, pat, n)
            s = re.sub(pat, rep, s)
        open(path, "w").write(s)

    sm_thread = r"(const auto sm_idx = static_cast<int>\(blockIdx\.x\), thread_idx = static_cast<int>\(threadIdx\.x\);\n)"
    sm_only = r"(    const auto sm_idx = static_cast<int>\(blockIdx\.x\);\n)"
    barrier_end = r"gin, workspace_layout\.get_barrier_signals\(\), 0, rank_idx, sm_idx, thread_idx\);"
    enter = lambda k: rf"\1    ep_instr_enter({k});\n    EpInstrExit ep_instr_exit({k});\n"
    edit("impls/ep/dispatch.cuh", [
        # 5: the CTA's first dispatch warp issued all its tokens (TMA loads, slot atomics, remote
        # TMA stores); 6: SM 0 has the grid-reduced local counts, before the cross-rank exchange.
        (r"(\n        \}\n    \}\n\n    // Barrier to ensure data arrival\n)",
         r"\n        }\n        if (dispatch_warp_idx == 0 and lane_idx == 0) ep_instr_stamp_lane(0, 5);\n    }\n\n    // Barrier to ensure data arrival\n"),
        (r"(            // TODO: for further optimization, we can fuse rank and expert counters\n)",
         r"            ep_instr_stamp(0, 6);\n\1"),
        (sm_thread, enter(D)),
        (r"(\n    // Different warp roles\n)", r"\n    ep_instr_stamp(0, 1);\1"),
        (r"(            ptx::named_barrier<kNumNotifyThreads>\(kNotifyBarrierIndex\);\n\n            // Reduce expert count)",
         r"            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);\n            ep_instr_stamp(0, 2);\n\n            // Reduce expert count"),
        (r"(\n    // Barrier to ensure data arrival\n)", r"\n    __syncthreads();\n    ep_instr_stamp(0, 3);\1"),
        (r"(\n    // Trigger the copy epilogue kernel\n)", r"\n    ep_instr_stamp(0, 4);\1"),
    ])
    edit("impls/ep/dispatch_copy_epilogue.cuh", [
        (sm_thread, enter(DCOPY)),
        (r"(    cudaGridDependencySynchronize\(\);\n)", r"\1    ep_instr_stamp(1, 1);\n"),
    ])
    edit("impls/ep/combine.cuh", [
        (sm_only, enter(C)),
        (r"(\n    // Do TMA writes into the remote buffers\n)", r"\n    ep_instr_stamp(2, 1);\1"),
        (r"(\n    // Final barrier to ensure data arrival\n)", r"\n    __syncthreads();\n    ep_instr_stamp(2, 3);\1"),
        (r"(comm::kCombineTag1, true, true, false>\(\n        " + barrier_end + r"\n)",
         r"\1    ep_instr_stamp(2, 4);\n"),
    ])
    edit("impls/ep/combine_reduce_epilogue.cuh", [
        (sm_only, enter(CRED)),
        (r"(    cudaGridDependencySynchronize\(\);\n)", r"\1    ep_instr_stamp(3, 1);\n"),
    ])


def analyze(raw, layers):
    """raw: [K, P, L, S] int64 globaltimer ns (0 = unset). Per-layer segments in us."""
    t = raw.double() / 1000.0
    used = raw[:, ENTRY] != 0  # [K, L, S]
    rows = []
    for l in range(1, layers - 1):
        def span(k, l=l):
            m = used[k, l]
            return t[k, ENTRY, l][m].min().item(), t[k, EXIT, l][m].max().item(), m

        def ph(k, p, l, m, red="max"):
            v = t[k, p, l][m]
            v = v[v > 0]
            return (v.max() if red == "max" else v.min()).item()

        d0, d1, dm = span(D)
        c0, c1, cm = span(C)
        p0, p1, pm = span(DCOPY)
        r0, r1, rm = span(CRED)
        nd0 = t[D, ENTRY, l + 1][used[D, l + 1]].min().item()
        dbar = ph(D, 1, l, dm)
        dwork = ph(D, 3, l, dm)
        dend = ph(D, 4, l, dm)
        notify = t[D, 2, l, 0].item() - t[D, 1, l, 0].item()
        data_warps = ph(D, 5, l, dm) - dbar
        pwait = ph(DCOPY, 1, l, pm)
        cbar = ph(C, 1, l, cm)
        cwork = ph(C, 3, l, cm)
        cend = ph(C, 4, l, cm)
        rwait = ph(CRED, 1, l, rm)
        seg = {
            "D prologue barrier": dbar - d0,
            "D work (max of notify, data warps)": dwork - dbar,
            "  D notify (SM0)": notify,
            "  D data warps (warp 0 of each CTA)": data_warps,
            "D end barrier": dend - dwork,
            "D tail (after end barrier)": d1 - dend,
            "gap D end -> Dcopy past PDL wait": pwait - d1,
            "Dcopy copy": p1 - pwait,
            "gap Dcopy end -> C start": c0 - p1,
            "C prologue barrier": cbar - c0,
            "C work": cwork - cbar,
            "C end barrier": cend - cwork,
            "C tail (after end barrier)": c1 - cend,
            "gap C end -> Creduce past PDL wait": rwait - c1,
            "Creduce reduce": r1 - rwait,
            "gap Creduce end -> next D start": nd0 - r1,
            "(Dcopy CTAs launched early: start - D end)": p0 - d1,
            "(Creduce CTAs launched early: start - C end)": r0 - c1,
            "layer = next D start - D start": nd0 - d0,
        }
        rows.append(seg)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, nargs="+", default=[8, 256])
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--plain", action="store_true", help="uninstrumented DeepEP: replay / L only")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    assert args.layers <= L_MAX

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    n_stamps = K * P * L_MAX * S_MAX
    buf_words = n_stamps + (8 + K * S_MAX) // 2 + 8  # stamps (u64) + counters (u32) as u64 words
    stamps = torch.zeros(buf_words, dtype=torch.int64, device="cuda")
    if not args.plain:
        root = f"/tmp/deepep_layer_instr_rank{rank}"
        shutil.rmtree(root, ignore_errors=True)
        shutil.copytree(os.path.join(os.path.dirname(deep_ep.__file__), "include"), os.path.join(root, "include"))
        patch(root, stamps.data_ptr())
        from deep_ep.utils.find_pkgs import find_nccl_root

        deep_ep._C.init_jit(root, find_nccl_root())

    dist.init_process_group("nccl", rank=rank, world_size=world,
                            device_id=torch.device("cuda", local_rank))
    group = dist.new_group(list(range(world)))
    os.environ.setdefault("EP_DISABLE_GIN", "1")
    buf = deep_ep.EPBuffer(group, num_max_tokens_per_rank=args.max_tokens, hidden=HIDDEN,
                           num_topk=TOPK, allow_hybrid_mode=False, explicitly_destroy=True)
    sms = buf.get_theoretical_num_sms(EXPERTS, TOPK)
    tt = torch.tensor([sms], dtype=torch.int32, device="cuda")
    dist.all_reduce(tt, op=dist.ReduceOp.MAX)
    sms = int(tt.item())

    lines = []
    for tokens in args.tokens:
        gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
        x = (torch.randn(tokens, HIDDEN, device="cuda", generator=gen) * 0.5).bfloat16()
        ids = torch.rand(tokens, EXPERTS, device="cuda", generator=gen).topk(TOPK, dim=1).indices.long().contiguous()
        probs = torch.rand(tokens, TOPK, device="cuda", generator=gen)

        def layer():
            recv_x, _, _, handle, _ = buf.dispatch(
                x, topk_idx=ids, topk_weights=probs, num_experts=EXPERTS,
                num_max_tokens_per_rank=args.max_tokens, num_sms=sms, do_cpu_sync=False,
                do_expand=False)
            buf.combine(recv_x, handle=handle)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                layer()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(args.layers):
                layer()
        per_layer, segs = [], []
        for it in range(args.iters + 3):
            stamps.zero_()
            dist.barrier()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            torch.cuda.synchronize()
            if it < 3:
                continue
            per_layer.append(a.elapsed_time(b) * 1000.0 / args.layers)
            if not args.plain:
                raw = stamps[:n_stamps].view(K, P, L_MAX, S_MAX).cpu()
                segs.extend(analyze(raw, args.layers))
        del graph
        med_layer = statistics.median(per_layer)
        keys = list(segs[0]) if segs else []
        local = torch.tensor([[med_layer] + [statistics.median(s[k] for s in segs) for k in keys]],
                             device="cuda", dtype=torch.float64)
        allr = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(allr, local)
        if rank == 0:
            allr = torch.cat(allr).cpu()
            mode = "PLAIN (uninstrumented)" if args.plain else "instrumented"
            lines.append(f"{mode} tokens/rank={tokens} DeepEP num_sms={sms} layers={args.layers}: "
                         f"median over {len(per_layer)} replays x {max(1, args.layers - 2)} inner layers; per rank r0..r{world - 1}")
            lines.append(f"  {'graph replay / layers':44s} " + "  ".join(f"{v:7.2f}" for v in allr[:, 0].tolist()) + "  us")
            closure = []
            for i, k in enumerate(keys):
                lines.append(f"  {k:44s} " + "  ".join(f"{v:7.2f}" for v in allr[:, i + 1].tolist()) + "  us")
            if keys:
                main_keys = [k for k in keys if not k.startswith(" ") and not k.startswith("(") and not k.startswith("layer")]
                idx = [keys.index(k) + 1 for k in main_keys]
                total = allr[:, idx].sum(1)
                lines.append(f"  {'sum of segments (closure check)':44s} " + "  ".join(f"{v:7.2f}" for v in total.tolist()) + "  us")
            print("\n".join(lines[-(len(keys) + 3):]), flush=True)
        dist.barrier()
    if rank == 0 and args.out:
        with open(args.out, "a") as f:
            f.write("\n".join(lines) + "\n")
    buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
