"""In-kernel phase timeline of DeepEP's dispatch and combine (measurement only).

DeepEP JIT-compiles its kernels from the headers under <library root>/include. This script copies
the installed headers to a per-rank scratch root, inserts timestamp stores at the phase boundaries
of its four EP kernels, and points DeepEP's JIT at the copy (deep_ep._C.init_jit) before any
kernel is compiled. The installed package is not modified, and nothing else in the kernels
changes except, before the "work done" stamps, one __syncthreads that every thread reaches anyway
before the next grid-wide sync.

Stamps (thread 0 of every CTA writes %globaltimer and clock64 into a device buffer whose address
is compiled into the copy):
  dispatch_impl              0 entry | 1 prologue barrier passed | 2 notify done (SM 0: counts
                             exchanged, prefix sums written) | 3 CTA's work done | 4 end barrier passed
  dispatch_copy_epilogue     0 entry | 1 PDL wait passed (dispatch finished) | 2 exit
  combine_impl               0 entry | 1 prologue barrier passed | 3 CTA's work done | 4 end barrier passed
  combine_reduce_epilogue    0 entry | 1 PDL wait passed | 2 exit

The timed body is a CUDA graph of --layers back-to-back MoE layers (fresh dispatch + combine, as
DeepEPDispatcher calls them); the stamps left by the last layer of each replay are read back.

    python3 inference-bench/microbench/deepep_phase_timeline.py --tokens 8 256 (one process per GPU)
"""

import argparse
import os
import re
import shutil
import statistics

import deep_ep  # noqa: F401  (import before NCCL init: DeepEP's duplicate-NCCL check)
import torch
import torch.distributed as dist

KERNELS = ["dispatch", "dispatch_copy_epilogue", "combine", "combine_reduce_epilogue"]
PHASES, MAX_SMS = 8, 256
EXPERTS, TOPK, HIDDEN = 512, 22, 2048

STAMP_HEADER = r"""
#pragma once
// Measurement-only phase stamps (deepep_phase_timeline.py).
#define EP_INSTR_PTR (reinterpret_cast<unsigned long long*>({addr}ull))
__device__ __forceinline__ unsigned long long ep_instr_globaltimer() {{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}}
__device__ __forceinline__ void ep_instr_stamp(int k, int p) {{
    if (threadIdx.x == 0) {{
        const int i = ((k * {phases} + p) * {max_sms} + blockIdx.x) * 2;
        EP_INSTR_PTR[i] = ep_instr_globaltimer();
        EP_INSTR_PTR[i + 1] = clock64();
    }}
}}
__device__ __forceinline__ void ep_instr_stamp_lane(int k, int p) {{
    // Caller picks the thread; still one slot per CTA.
    const int i = ((k * {phases} + p) * {max_sms} + blockIdx.x) * 2;
    EP_INSTR_PTR[i] = ep_instr_globaltimer();
    EP_INSTR_PTR[i + 1] = clock64();
}}
struct EpInstrExitStamp {{
    int k, p;
    __device__ __forceinline__ EpInstrExitStamp(int k_, int p_) : k(k_), p(p_) {{}}
    __device__ __forceinline__ ~EpInstrExitStamp() {{ ep_instr_stamp(k, p); }}
}};
"""


def patch(root, addr):
    """Insert the stamps into the copied headers; assert every anchor is found exactly once."""
    inc = os.path.join(root, "include", "deep_ep")
    with open(os.path.join(inc, "common", "ep_instr.cuh"), "w") as f:
        f.write(STAMP_HEADER.format(addr=hex(addr), phases=PHASES, max_sms=MAX_SMS))

    def edit(rel, subs):
        path = os.path.join(inc, rel)
        s = open(path).read()
        s = s.replace("#pragma once\n", "#pragma once\n#include <deep_ep/common/ep_instr.cuh>\n", 1)
        for pat, rep in subs:
            n = len(re.findall(pat, s))
            assert n == 1, (rel, pat, n)
            s = re.sub(pat, rep, s)
        open(path, "w").write(s)

    barrier_end = r"gin, workspace_layout\.get_barrier_signals\(\), 0, rank_idx, sm_idx, thread_idx\);"
    edit("impls/ep/dispatch.cuh", [
        # 5: the CTA's first dispatch warp has issued all its tokens (TMA loads, slot atomics,
        # remote TMA stores), before the end barrier.
        (r"(\n        \}\n    \}\n\n    // Barrier to ensure data arrival\n)",
         r"\n        }\n        if (dispatch_warp_idx == 0 and lane_idx == 0) ep_instr_stamp_lane(0, 5);\n    }\n\n    // Barrier to ensure data arrival\n"),
        # 6: SM 0 has the grid-reduced local counts, before the cross-rank count exchange.
        (r"(            // TODO: for further optimization, we can fuse rank and expert counters\n)",
         r"            ep_instr_stamp(0, 6);\n\1"),
        (r"(const auto sm_idx = static_cast<int>\(blockIdx\.x\), thread_idx = static_cast<int>\(threadIdx\.x\);\n)",
         r"\1    ep_instr_stamp(0, 0);\n"),
        (r"(\n    // Different warp roles\n)", r"\n    ep_instr_stamp(0, 1);\1"),
        (r"(            ptx::named_barrier<kNumNotifyThreads>\(kNotifyBarrierIndex\);\n\n            // Reduce expert count)",
         r"            ptx::named_barrier<kNumNotifyThreads>(kNotifyBarrierIndex);\n            ep_instr_stamp(0, 2);\n\n            // Reduce expert count"),
        (r"(\n    // Barrier to ensure data arrival\n)", r"\n    __syncthreads();\n    ep_instr_stamp(0, 3);\1"),
        (r"(\n    // Trigger the copy epilogue kernel\n)", r"\n    ep_instr_stamp(0, 4);\1"),
    ])
    edit("impls/ep/dispatch_copy_epilogue.cuh", [
        (r"(const auto sm_idx = static_cast<int>\(blockIdx\.x\), thread_idx = static_cast<int>\(threadIdx\.x\);\n)",
         r"\1    ep_instr_stamp(1, 0);\n    EpInstrExitStamp ep_instr_exit(1, 2);\n"),
        (r"(    cudaGridDependencySynchronize\(\);\n)", r"\1    ep_instr_stamp(1, 1);\n"),
    ])
    edit("impls/ep/combine.cuh", [
        (r"(    const auto sm_idx = static_cast<int>\(blockIdx\.x\);\n)", r"\1    ep_instr_stamp(2, 0);\n"),
        (r"(\n    // Do TMA writes into the remote buffers\n)", r"\n    ep_instr_stamp(2, 1);\1"),
        (r"(\n    // Final barrier to ensure data arrival\n)", r"\n    __syncthreads();\n    ep_instr_stamp(2, 3);\1"),
        (r"(comm::kCombineTag1, true, true, false>\(\n        " + barrier_end + r"\n)",
         r"\1    ep_instr_stamp(2, 4);\n"),
    ])
    edit("impls/ep/combine_reduce_epilogue.cuh", [
        (r"(    const auto sm_idx = static_cast<int>\(blockIdx\.x\);\n)",
         r"\1    ep_instr_stamp(3, 0);\n    EpInstrExitStamp ep_instr_exit(3, 2);\n"),
        (r"(    cudaGridDependencySynchronize\(\);\n)", r"\1    ep_instr_stamp(3, 1);\n"),
    ])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, nargs="+", default=[8, 256])
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument("--num-sms", type=int, default=0, help="0: DeepEP's estimate (as served)")
    ap.add_argument("--barrier-only", action="store_true",
                    help="time DeepEP's standalone barrier kernel (1 SM, no grid sync) and an empty "
                         "kernel in CUDA graphs instead of the phase timeline")
    ap.add_argument("--cached", action="store_true",
                    help="cached dispatch (reuse one layout handle: no notify warps, slots reused)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    # Stamp buffer, then the instrumented header copy pointing at it, then DeepEP's JIT.
    stamps = torch.zeros(len(KERNELS) * PHASES * MAX_SMS * 2, dtype=torch.int64, device="cuda")
    src = os.path.dirname(deep_ep.__file__)
    root = f"/tmp/deepep_instr_rank{rank}"
    shutil.rmtree(root, ignore_errors=True)
    shutil.copytree(os.path.join(src, "include"), os.path.join(root, "include"))
    patch(root, stamps.data_ptr())
    from deep_ep.utils.find_pkgs import find_nccl_root

    deep_ep._C.init_jit(root, find_nccl_root())

    dist.init_process_group("nccl", rank=rank, world_size=world,
                            device_id=torch.device("cuda", local_rank))
    group = dist.new_group(list(range(world)))
    os.environ.setdefault("EP_DISABLE_GIN", "1")
    buf = deep_ep.EPBuffer(group, num_max_tokens_per_rank=args.max_tokens, hidden=args.hidden,
                           num_topk=TOPK, allow_hybrid_mode=False, explicitly_destroy=True)
    sms = args.num_sms or buf.get_theoretical_num_sms(EXPERTS, TOPK)
    t = torch.tensor([sms], dtype=torch.int32, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    sms = int(t.item())

    lines = []
    if args.barrier_only:
        from deep_ep.comm import barrier as deepep_barrier

        def chain(fn, n=200):
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                fn()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(n):
                    fn()
            g.replay()
            torch.cuda.synchronize()
            ts = []
            for _ in range(9):
                dist.barrier()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                g.replay()
                b.record()
                torch.cuda.synchronize()
                ts.append(a.elapsed_time(b) * 1000.0 / n)
            v = torch.tensor([sorted(ts)[4]], device="cuda")
            dist.all_reduce(v, op=dist.ReduceOp.MAX)
            return v.item()

        scratch = torch.zeros(1, device="cuda")
        empty = chain(lambda: scratch.add_(0))  # one tiny elementwise kernel: the launch floor
        bar = chain(lambda: deepep_barrier(buf, wait_comm_stream=False))
        if rank == 0:
            print(f"DeepEP standalone barrier kernel (1 SM, cooperative): {bar:.2f} us per launch; "
                  f"empty kernel {empty:.2f} us; barrier - empty {bar - empty:.2f} us", flush=True)
        buf.destroy()
        dist.destroy_process_group()
        return
    for tokens in args.tokens:
        gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
        x = (torch.randn(tokens, args.hidden, device="cuda", generator=gen) * 0.5).bfloat16()
        ids = torch.rand(tokens, EXPERTS, device="cuda", generator=gen).topk(TOPK, dim=1).indices.long().contiguous()
        probs = torch.rand(tokens, TOPK, device="cuda", generator=gen)

        def fresh():
            return buf.dispatch(
                x, topk_idx=ids, topk_weights=probs, num_experts=EXPERTS,
                num_max_tokens_per_rank=args.max_tokens, num_sms=sms, do_cpu_sync=False,
                do_expand=False)

        handle0 = fresh()[3] if args.cached else None
        torch.cuda.synchronize()

        def layer():
            if args.cached:
                recv_x, _, _, handle, _ = buf.dispatch(x, handle=handle0, topk_weights=probs,
                                                       num_sms=sms, do_cpu_sync=False, do_expand=False)
            else:
                recv_x, _, _, handle, _ = fresh()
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
        samples, replay_us = [], []
        for it in range(args.iters + 3):
            stamps.zero_()
            dist.barrier()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            graph.replay()
            ev1.record()
            torch.cuda.synchronize()
            if it >= 3:
                samples.append(stamps.view(len(KERNELS), PHASES, MAX_SMS, 2).cpu())
                replay_us.append(ev0.elapsed_time(ev1) * 1000.0)
        del graph

        def segs(s):
            """Per-replay phase durations (us) on this GPU, from the globaltimer stamps."""
            g = s[..., 0].double() / 1000.0  # [kernel, phase, sm] us
            c = s[..., 1].double()
            n = (s[0, 0, :, 0] != 0).sum().item()  # CTAs of the dispatch kernel
            d, dc, cb, cr = g[0, :, :n], g[1], g[2], g[3]
            ncp = (s[1, 0, :, 0] != 0).sum().item()
            ncb = (s[2, 0, :, 0] != 0).sum().item()
            ncr = (s[3, 0, :, 0] != 0).sum().item()
            dc, cb, cr = dc[:, :ncp], cb[:, :ncb], cr[:, :ncr]
            out = {
                "D.launch_skew": d[0].max() - d[0].min(),
                "D.prologue_barrier": d[1].max() - d[0].min(),
                "D.notify(SM0)": d[2, 0] - d[1, 0],
                "D.work": d[3].max() - d[1].max(),
                "D.data_warps(max CTA warp0)": d[5].max() - d[1].max(),
                "D.notify.local_count(SM0)": d[6, 0] - d[1, 0],
                "D.notify.exchange(SM0)": d[2, 0] - d[6, 0],
                "D.end_barrier": d[4].max() - d[3].max(),
                "D.total": d[4].max() - d[0].min(),
                "Dcopy.wait_after_D_end": dc[1].max() - d[4].max(),
                "Dcopy.copy": dc[2].max() - dc[1].max(),
                "C.start_after_Dcopy": cb[0].min() - dc[2].max(),
                "C.prologue_barrier": cb[1].max() - cb[0].min(),
                "C.work": cb[3].max() - cb[1].max(),
                "C.end_barrier": cb[4].max() - cb[3].max(),
                "C.total": cb[4].max() - cb[0].min(),
                "Creduce.wait_after_C_end": cr[1].max() - cb[4].max(),
                "Creduce.reduce": cr[2].max() - cr[1].max(),
                "layer.total(D start->Creduce end)": cr[2].max() - d[0].min(),
                # Same-SM clock64 cross-checks (cycles), SM 0.
                "D.prologue_barrier.SM0.cycles": c[0, 1, 0] - c[0, 0, 0],
                "D.end_barrier.SM0.cycles": c[0, 4, 0] - c[0, 3, 0],
            }
            return {k: float(v) for k, v in out.items()}, (n, ncp, ncb, ncr)

        per = [segs(s) for s in samples]
        for p_, r_ in zip(per, replay_us):
            # Graph replay / layers vs the last layer's in-kernel span: the remainder is time
            # between layers (previous reduce epilogue end -> next dispatch start) plus replay start.
            p_[0]["graph.replay_per_layer"] = r_ / args.layers
            p_[0]["graph.per_layer - layer.total"] = r_ / args.layers - p_[0]["layer.total(D start->Creduce end)"]
        ctas = per[0][1]
        keys = list(per[0][0])
        med = torch.tensor([[statistics.median(p[0][k] for p in per) for k in keys]], device="cuda")
        allm = [torch.empty_like(med) for _ in range(world)]
        dist.all_gather(allm, med)
        if rank == 0:
            allm = torch.cat(allm).cpu()
            lines.append(f"{'CACHED ' if args.cached else ''}tokens/rank={tokens}, DeepEP num_sms={sms}, CTAs (dispatch, copy, combine, reduce)={ctas}; "
                         f"median over {len(per)} replays of the last of {args.layers} layers; per rank r0..r{world - 1}:")
            for i, k in enumerate(keys):
                unit = "cyc" if k.endswith("cycles") else "us"
                lines.append(f"  {k:36s} " + "  ".join(f"{v:8.2f}" for v in allm[:, i].tolist()) + f"  {unit}")
            print("\n".join(lines[-len(keys) - 1:]), flush=True)
        dist.barrier()
    if rank == 0 and args.out:
        with open(args.out, "a") as f:
            f.write("\n".join(lines) + "\n")
    buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
