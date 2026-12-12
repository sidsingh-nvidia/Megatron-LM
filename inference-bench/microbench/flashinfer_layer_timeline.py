"""Measured per-layer timeline of FlashInfer's one-sided MoE all-to-all, called as vLLM calls it.

The counterpart of deepep_layer_timeline.py / ours_layer_timeline.py with the same probe
semantics. FlashInfer's TRT-LLM moeAlltoAllKernels.cu is copied, %globaltimer stamps are inserted
(the stamp buffer's address compiled in), and the module is JIT-built under a new name from
FlashInfer's own JitSpec (same sources, flags and include paths otherwise);
flashinfer.comm.trtllm_moe_alltoall is pointed at it. The installed (AOT) kernels are untouched.

Kernels per layer (vLLM 0.32 flashinfer_nvlink_one_sided, BF16):
  0 prepare-dispatch   zero the send counters, bump the round flag
  1 dispatch           one CTA per token: per-destination slot atomics, remote copies; the last
                       CTA writes its send counts to every peer, fences and flags every peer, and
                       waits for every peer's flag
  2 sanitize           rewrite received expert ids past each source's count to -1
  3 prepare-combine    bump the flag, copy the expert output into the workspace
  4 combine            start barrier (block 0 flags every peer, every block polls), pull + reduce
All are PDL launches: each kernel's CTAs may start early and wait for the previous kernel.

Stamps: 0 entry, 1 PDL wait passed, 2 slots allocated (dispatch), 3 data issued (dispatch) /
barrier passed (combine), 7 exit (every warp's lane 0, atomic max). Per layer, segments follow
the critical path in launch order, each from the end of the previous one.

    python3 inference-bench/microbench/flashinfer_layer_timeline.py --tokens 8 256 --layers 16
"""

import argparse
import os
import re
import shutil
import statistics

import torch
import torch.distributed as dist

K, P, L_MAX, S_MAX = 5, 8, 32, 1024
PD, D, SAN, PC, C = 0, 1, 2, 3, 4
ENTRY, PDL, SLOTS, MID, EXIT = 0, 1, 2, 3, 7
EXPERTS, TOPK, HIDDEN = 512, 22, 2048

STAMP_CODE = r"""
// ---- measurement-only stamps (flashinfer_layer_timeline.py) ----
#define FII_BASE (reinterpret_cast<unsigned long long*>({addr}ull))
__device__ __forceinline__ unsigned long long fii_now() {{
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}}
__device__ __forceinline__ unsigned int* fii_counter(int k) {{
  return reinterpret_cast<unsigned int*>(FII_BASE + {K} * {P} * {L} * {S}) + k;
}}
__device__ __forceinline__ unsigned int* fii_instance(int k) {{
  return reinterpret_cast<unsigned int*>(FII_BASE + {K} * {P} * {L} * {S}) + 8 + k * {S} + blockIdx.x % {S};
}}
__device__ __forceinline__ unsigned long long* fii_slot(int k, int p, unsigned int inst) {{
  return FII_BASE + ((k * {P} + p) * {L} + inst) * {S} + blockIdx.x % {S};
}}
__device__ __forceinline__ unsigned int fii_inst(int k) {{
  return *reinterpret_cast<volatile unsigned int*>(fii_instance(k));
}}
__device__ __forceinline__ void fii_enter(int k) {{
  if (threadIdx.x == 0) {{
    auto const t = fii_now();
    unsigned int const inst = (atomicAdd(fii_counter(k), 1u) / gridDim.x) % {L};
    *fii_instance(k) = inst;
    *fii_slot(k, 0, inst) = t;
    __threadfence_block();
  }}
  __syncthreads();
}}
__device__ __forceinline__ void fii_stamp(int k, int p) {{
  if (threadIdx.x == 0) *fii_slot(k, p, fii_inst(k)) = fii_now();
}}
struct FiiExit {{
  int k;
  __device__ __forceinline__ explicit FiiExit(int k_) : k(k_) {{}}
  __device__ __forceinline__ ~FiiExit() {{
    if ((threadIdx.x & 31) == 0) atomicMax(fii_slot(k, {EXIT}, fii_inst(k)), fii_now());
  }}
}};
// ---- end stamps ----
"""


def _func_body(src, signature_start):
    """[start, end) of the body (after the opening brace) of the kernel starting at signature."""
    i = src.index(signature_start)
    brace = src.index(") {\n", i) + len(") {\n")
    depth, j = 1, brace
    while depth:
        c = src[j]
        depth += (c == "{") - (c == "}")
        j += 1
    return brace, j - 1


def patch_source(src, addr):
    # Stamp helpers after the include block (before the first namespace).
    ns = src.index("namespace tensorrt_llm")
    src = src[:ns] + STAMP_CODE.format(addr=hex(addr), K=K, P=P, L=L_MAX, S=S_MAX, EXIT=EXIT) + src[ns:]

    def edit(signature, k, subs):
        nonlocal src
        a, b = _func_body(src, signature)
        body = src[a:b]
        for old, new in subs:
            assert body.count(old) == 1, (signature, old, body.count(old))
            body = body.replace(old, new)
        body = f"  fii_enter({k});\n  FiiExit fii_exit({k});\n" + body
        src = src[:a] + body + src[b:]

    pdl = "  if (enable_pdl) cudaGridDependencySynchronize();\n"
    edit("__global__ void moeA2APrepareDispatchKernel(", PD, [(pdl, pdl + f"  fii_stamp({PD}, {PDL});\n")])
    edit("__global__ void moeA2ADispatchKernel(", D, [
        ("    if (enable_pdl) cudaGridDependencySynchronize();\n#endif\n\n    // Prepare per-policy",
         f"    if (enable_pdl) cudaGridDependencySynchronize();\n    fii_stamp({D}, {PDL});\n#endif\n\n    // Prepare per-policy"),
        ("    // Sync before dispatching data\n    __syncthreads();\n",
         f"    // Sync before dispatching data\n    __syncthreads();\n    fii_stamp({D}, {SLOTS});\n"),
        ("    __syncthreads();\n  }\n\n#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))\n  cudaTriggerProgrammaticLaunchCompletion();",
         f"    __syncthreads();\n    fii_stamp({D}, {MID});\n  }}\n\n#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))\n  cudaTriggerProgrammaticLaunchCompletion();"),
    ])
    edit("__global__ void moeA2ASanitizeExpertIdsKernel(", SAN, [(pdl, pdl + f"  fii_stamp({SAN}, {PDL});\n")])
    edit("__global__ void moeA2APrepareCombineKernel(", PC, [(pdl, pdl + f"  fii_stamp({PC}, {PDL});\n")])
    edit("__global__ void moeA2ACombineKernel(", C, [
        (pdl + "#endif\n\n#if !DISABLE_SYNC_FOR_PROFILING", pdl + f"  fii_stamp({C}, {PDL});\n#endif\n\n#if !DISABLE_SYNC_FOR_PROFILING"),
        ("  __syncthreads();\n#endif\n\n  if (local_num_tokens == 0) return;",
         f"  __syncthreads();\n  fii_stamp({C}, {MID});\n#endif\n\n  if (local_num_tokens == 0) return;"),
    ])
    return src


def install(rank, addr):
    """JIT-build the stamped copy under a new name and point MoeAlltoAll at it."""
    import flashinfer.comm.trtllm_moe_alltoall as tm
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import gen_jit_spec

    kdir = jit_env.FLASHINFER_CSRC_DIR / "nv_internal" / "tensorrt_llm" / "kernels" / "communicationKernels"
    work = f"/tmp/fi_instr_rank{rank}"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    src = patch_source(open(kdir / "moeAlltoAllKernels.cu").read(), addr)
    path = os.path.join(work, "moeAlltoAllKernels_instr.cu")
    open(path, "w").write(src)
    common = jit_env.FLASHINFER_CSRC_DIR / "nv_internal" / "cpp" / "common"

    def gen_instr():
        return gen_jit_spec(
            f"mnnvl_moe_alltoall_instr_r{rank}",
            [jit_env.FLASHINFER_CSRC_DIR / "trtllm_moe_alltoall.cu", path,
             common / "envUtils.cpp", common / "tllmException.cpp", common / "logger.cpp",
             common / "stringUtils.cpp"],
            extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR / "nv_internal"),
                                 str(jit_env.FLASHINFER_CSRC_DIR / "nv_internal" / "include"),
                                 str(kdir)],
            extra_cuda_cflags=["-DENABLE_BF16"],
        )

    tm.gen_moe_alltoall_module = gen_instr
    if hasattr(tm.get_moe_alltoall_module, "cache_clear"):
        tm.get_moe_alltoall_module.cache_clear()


def analyze(raw, layers):
    t = raw.double() / 1000.0
    used = raw[:, ENTRY] != 0
    rows = []

    def mx(k, p, l):
        v = t[k, p, l][used[k, l]]
        v = v[v > 0]
        return v.max().item()

    for l in range(1, layers - 1):
        pd_pdl, pd_end = mx(PD, PDL, l), mx(PD, EXIT, l)
        d_pdl, d_slots, d_data, d_end = mx(D, PDL, l), mx(D, SLOTS, l), mx(D, MID, l), mx(D, EXIT, l)
        s_pdl, s_end = mx(SAN, PDL, l), mx(SAN, EXIT, l)
        pc_pdl, pc_end = mx(PC, PDL, l), mx(PC, EXIT, l)
        c_pdl, c_bar, c_end = mx(C, PDL, l), mx(C, MID, l), mx(C, EXIT, l)
        n_pd = mx(PD, PDL, l + 1)
        san_end = max(s_end, d_end)
        pc_eff_end = max(pc_end, san_end)
        rows.append({
            "prepare-dispatch kernel": pd_end - pd_pdl,
            "gap -> dispatch past PDL wait": d_pdl - pd_end,
            "dispatch slot atomics (-> all CTAs)": d_slots - d_pdl,
            "dispatch data issue (-> all CTAs)": d_data - d_slots,
            "dispatch end barrier (counts, flags, wait)": d_end - d_data,
            "sanitize (after dispatch end)": san_end - d_end,
            "prepare-combine copy (after sanitize)": pc_eff_end - san_end,
            "combine start barrier (incl. launch)": c_bar - pc_eff_end,
            "combine pull + reduce": c_end - c_bar,
            "gap -> next prepare-dispatch past PDL wait": n_pd - c_end,
            "(sanitize PDL pass - dispatch end)": s_pdl - d_end,
            "(combine PDL pass - prepare-combine end)": c_pdl - pc_end,
            "layer = next prepare-dispatch - prepare-dispatch": n_pd - pd_pdl,
        })
        # Waves: CTAs of a kernel that only start after another CTA of it has exited (they could
        # not be resident together), and the CTA count.
        for name, k in (("dispatch", D), ("combine", C), ("prepare-combine", PC)):
            m = used[k, l]
            ent, ext = t[k, ENTRY, l][m], t[k, EXIT, l][m]
            ext = ext[ext > 0]
            rows[-1][f"[{name} CTAs]"] = float(m.sum().item())
            rows[-1][f"[{name} CTAs starting after a CTA exited]"] = float((ent > ext.min()).sum().item()) if len(ext) else 0.0
    return rows


class Communicator:
    def __init__(self, group):
        self._group = group

    def Get_rank(self):
        return self._group.rank()

    def Get_size(self):
        return self._group.size()

    def allgather(self, data):
        out = [None] * self.Get_size()
        dist.all_gather_object(out, data, group=self._group)
        return out

    def bcast(self, data, root):
        obj = [data]
        dist.broadcast_object_list(obj, src=root, group=self._group)
        return obj[0]

    def barrier(self):
        dist.barrier(group=self._group)

    def Split(self, color, key):
        return self


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, nargs="+", default=[8, 256])
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    n_stamps = K * P * L_MAX * S_MAX
    stamps = torch.zeros(n_stamps + (8 + K * S_MAX) // 2 + 8, dtype=torch.int64, device="cuda")
    if not args.plain:
        install(rank, stamps.data_ptr())

    from flashinfer.comm import Mapping
    from flashinfer.comm.mnnvl import MnnvlConfig
    from flashinfer.comm.trtllm_moe_alltoall import MoeAlltoAll, moe_a2a_get_workspace_size_per_rank

    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", local_rank))
    cpu_group = dist.new_group(list(range(world)), backend="gloo")
    ws_size = moe_a2a_get_workspace_size_per_rank(
        ep_size=world, max_num_tokens=args.max_tokens,
        total_dispatch_payload_size_per_token=HIDDEN * 2 + TOPK * 8,
        combine_payload_size_per_token=HIDDEN * 2)
    mapping = Mapping(world, rank, torch.cuda.device_count(), tp_size=world, moe_ep_size=world)
    a2a = MoeAlltoAll(mapping=mapping, max_num_tokens=args.max_tokens, top_k=TOPK, num_experts=EXPERTS,
                      workspace_size_per_rank=ws_size,
                      mnnvl_config=MnnvlConfig(comm_backend=Communicator(cpu_group)))
    dist.barrier()

    lines = []
    for tokens in args.tokens:
        gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
        x = (torch.randn(tokens, HIDDEN, device="cuda", generator=gen) * 0.5).bfloat16()
        ids = torch.rand(tokens, EXPERTS, device="cuda", generator=gen).topk(TOPK, dim=1).indices.int().contiguous()
        w = torch.rand(tokens, TOPK, device="cuda", generator=gen)
        expert_out = torch.zeros(world, tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)

        def layer():  # vLLM 0.32's prepare() + finalize() communication
            a2a.dispatch(token_selected_experts=ids, input_payloads=[x, ids, w], runtime_max_tokens_per_rank=tokens,
                         invalid_token_expert_id=-1, expert_id_payload_index=1)
            a2a.combine(payload=expert_out, runtime_max_tokens_per_rank=tokens, output=out)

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
                segs.extend(analyze(stamps[:n_stamps].view(K, P, L_MAX, S_MAX).cpu(), args.layers))
        del graph
        keys = list(segs[0]) if segs else []
        local = torch.tensor([[statistics.median(per_layer)] + [statistics.median(s[k] for s in segs) for k in keys]],
                             device="cuda", dtype=torch.float64)
        allr = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(allr, local)
        if rank == 0:
            allr = torch.cat(allr).cpu()
            mode = "PLAIN (uninstrumented)" if args.plain else "instrumented"
            lines.append(f"{mode} backend=flashinfer tokens/rank={tokens} layers={args.layers}: median over "
                         f"{len(per_layer)} replays x {max(1, args.layers - 2)} inner layers; per rank r0..r{world - 1}")
            lines.append(f"  {'graph replay / layers':52s} " + "  ".join(f"{v:7.2f}" for v in allr[:, 0].tolist()) + "  us")
            for i, k in enumerate(keys):
                lines.append(f"  {k:52s} " + "  ".join(f"{v:7.2f}" for v in allr[:, i + 1].tolist()) + "  us")
            if keys:
                idx = [i + 1 for i, k in enumerate(keys) if not k.startswith(("(", "[", "layer"))]
                lines.append(f"  {'sum of segments (closure check)':52s} " + "  ".join(f"{v:7.2f}" for v in allr[:, idx].sum(1).tolist()) + "  us")
            print("\n".join(lines[-(len(keys) + 3):]), flush=True)
        dist.barrier()
    if rank == 0 and args.out:
        with open(args.out, "a") as f:
            f.write("\n".join(lines) + "\n")
    del a2a
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
