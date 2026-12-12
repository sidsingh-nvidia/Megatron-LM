"""Measured per-layer timeline of our NVLink dispatch + combine, every kernel and every gap.

The counterpart of deepep_layer_timeline.py, with the same probe semantics: a measurement-only
copy of our Triton modules (torch_symm_triton/*, moe/metadata.py, moe/trtllm_bf16.py) is written
to a scratch package, %globaltimer stamps are inserted into the kernels the served (packed
routing) path launches, and the dispatcher module's names are pointed at the copies. The
production files are untouched.

Stamps ([kernel][phase][layer instance][program]):
  * entry: each program's first statement, before the idle-program early exit; the program takes
    its layer instance from a per-kernel counter (instances of one kernel never overlap);
  * exit: atomic max of %globaltimer as the program's last statement (Triton runs a scalar atomic
    once per program, after the program's threads are done with the preceding code);
  * dispatch: "data issued" before its end barrier; combine: "barrier passed" after its start
    barrier.
Kernels: 0 pack_routing, 1 dispatch (AGV 2-tensor or A2A), 2 combine (RSV or A2A pull),
3 the per-step metadata kernel (layer 1 only).

Per layer l (instances 1 .. L-2): spans, phases, gaps (pack end -> dispatch start, dispatch end
-> combine start, combine end -> next pack start) and the closure check against replay / L.
--plain runs the production kernels and reports replay / L only (the probes' own cost).

    python3 inference-bench/microbench/ours_layer_timeline.py --backend agv --tokens 8 256
"""

import argparse
import os
import re
import shutil
import statistics
import sys

import torch
import torch.distributed as dist

K, P, L_MAX, S_MAX = 4, 8, 32, 256
PACK, DISP, COMB, META = 0, 1, 2, 3
ENTRY, EXIT = 0, 7
EXPERTS, TOPK, HIDDEN = 512, 22, 2048

INSTR_PY = '''
import triton
import triton.language as tl

BASE: tl.constexpr = tl.constexpr({addr})
NK: tl.constexpr = tl.constexpr({K})
NP: tl.constexpr = tl.constexpr({P})
NL: tl.constexpr = tl.constexpr({L})
NS: tl.constexpr = tl.constexpr({S})


@triton.jit
def _now():
    return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64,
                                     is_pure=False, pack=1)


@triton.jit
def _base():
    return tl.full([], BASE, tl.int64).to(tl.pointer_type(tl.int64))


@triton.jit
def enter(k: tl.constexpr):
    t = _now()
    b = _base()
    c = tl.atomic_add(b + NK * NP * NL * NS + k, 1)
    inst = (c // tl.num_programs(0)) % NL
    tl.store(b + ((k * NP + 0) * NL + inst) * NS + tl.program_id(0) % NS, t)
    return inst


@triton.jit
def stamp(k: tl.constexpr, p: tl.constexpr, inst):
    tl.store(_base() + ((k * NP + p) * NL + inst) * NS + tl.program_id(0) % NS, _now())


@triton.jit
def leave(k: tl.constexpr, inst):
    tl.atomic_max(_base() + ((k * NP + 7) * NL + inst) * NS + tl.program_id(0) % NS, _now())
'''


def _func_span(src, name):
    m = re.search(rf"\ndef {name}\(", src)
    assert m, name
    start = m.start() + 1
    nxt = re.search(r"\n(?=[^\s)])", src[m.end():])  # next top-level line (not the signature's ")")
    end = m.end() + nxt.start() + 1 if nxt else len(src)
    return start, end


def _patch_func(src, name, subs, append=None):
    a, b = _func_span(src, name)
    body = src[a:b]
    for old, new in subs:
        assert body.count(old) == 1, (name, old, body.count(old))
        body = body.replace(old, new)
    if append:
        body = body.rstrip("\n") + "\n" + append + "\n\n\n"
    return src[:a] + body + src[b:]


def build(root, addr):
    """Scratch package <root>/symm_instr: instrumented copies of the served path's kernels."""
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    pkg = os.path.join(root, "symm_instr")
    shutil.rmtree(root, ignore_errors=True)
    shutil.copytree(os.path.join(repo, "megatron/core/inference/communication/torch_symm_triton"), pkg,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(repo, "megatron/core/inference/moe/metadata.py"), os.path.join(pkg, "metadata_i.py"))
    shutil.copy(os.path.join(repo, "megatron/core/inference/moe/trtllm_bf16.py"), os.path.join(pkg, "trtllm_bf16_i.py"))
    # Barrier code and its per-buffer state registry stay the production module's (unpatched,
    # and the registry is filled by the production SymmetricMemoryManager).
    with open(os.path.join(pkg, "barrier.py"), "w") as f:
        f.write("from megatron.core.inference.communication.torch_symm_triton import barrier as _prod\n\n\n"
                "def __getattr__(name):\n    return getattr(_prod, name)\n")
    with open(os.path.join(pkg, "_instr.py"), "w") as f:
        f.write(INSTR_PY.format(addr=addr, K=K, P=P, L=L_MAX, S=S_MAX))

    def edit(fname, fn):
        path = os.path.join(pkg, fname)
        s = open(path).read()
        imp = "from . import _instr  # measurement probes\n"
        fut = list(re.finditer(r"^from __future__ import .*\n", s, flags=re.M))
        if fut:  # __future__ imports must stay first
            s = s[:fut[-1].end()] + imp + s[fut[-1].end():]
        elif s.startswith('"""'):
            s = re.sub(r'^(""".*?"""\n)', lambda m: m.group(1) + imp, s, count=1, flags=re.S)
        else:
            s = imp + s
        s = fn(s)
        open(path, "w").write(s)

    pid = "    pid = tl.program_id(axis=0)\n"
    edit("variable_collectives.py", lambda s: _patch_func(
        _patch_func(s, "_multimem_all_gatherv_2tensor_kernel",
                    [(pid, pid + f"    _inst = _instr.enter({DISP})\n"),
                     ("    sync_threads()\n    symm_mem_sync_end(",
                      f"    _instr.stamp({DISP}, 3, _inst)\n    sync_threads()\n    symm_mem_sync_end(")],
                    append=f"    _instr.leave({DISP}, _inst)"),
        "_multimem_reduce_scatter_v_kernel",
        [(pid, pid + f"    _inst = _instr.enter({COMB})\n"),
         ("    sync_threads()\n\n    tid = tl.arange", f"    sync_threads()\n    _instr.stamp({COMB}, 1, _inst)\n\n    tid = tl.arange")],
        append=f"    _instr.leave({COMB}, _inst)"))
    edit("all_to_all_v.py", lambda s: _patch_func(
        _patch_func(s, "_a2a_dispatch_v_kernel",
                    [(pid, pid + f"    _inst = _instr.enter({DISP})\n"),
                     ("    sync_threads()\n    symm_mem_sync_end(",
                      f"    _instr.stamp({DISP}, 3, _inst)\n    sync_threads()\n    symm_mem_sync_end(")],
                    append=f"    _instr.leave({DISP}, _inst)"),
        "_a2a_combine_v_kernel",
        [(pid, pid + f"    _inst = _instr.enter({COMB})\n"),
         ("    sync_threads()\n\n    # Triton-3.6 fix", f"    sync_threads()\n    _instr.stamp({COMB}, 1, _inst)\n\n    # Triton-3.6 fix")],
        append=f"    _instr.leave({COMB}, _inst)"))
    edit("trtllm_bf16_i.py", lambda s: _patch_func(
        s, "_pack_routing_kernel",
        [("    offs = tl.program_id(0) * BLOCK", f"    _inst = _instr.enter({PACK})\n    offs = tl.program_id(0) * BLOCK")],
        append=f"    _instr.leave({PACK}, _inst)"))

    def meta(s):
        a, b = _func_span(s, "_fused_metadata_kernel")
        body = s[a:b]
        # First statement after the signature (and docstring, if any).
        m = re.search(r"\):\n(    \"\"\".*?\"\"\"\n)?", body, flags=re.S)
        body = body[:m.end()] + f"    _inst = _instr.enter({META})\n" + body[m.end():]
        body = body.rstrip("\n") + f"\n    _instr.leave({META}, _inst)\n\n\n"
        return s[:a] + body + s[b:]
    edit("metadata_i.py", meta)
    return root


def install(root):
    """Point the dispatcher module's kernel entry points at the instrumented copies."""
    sys.path.insert(0, root)
    import symm_instr
    import symm_instr.metadata_i as mi
    import symm_instr.trtllm_bf16_i as ti

    import megatron.core.transformer.moe.token_dispatcher_inference as tdi

    tdi.multimem_all_gatherv_2tensor = symm_instr.multimem_all_gatherv_2tensor
    tdi.multimem_reduce_scatter_v = symm_instr.multimem_reduce_scatter_v
    tdi.a2a_dispatch_v_2tensor = symm_instr.a2a_dispatch_v_2tensor
    tdi.a2a_combine_v = symm_instr.a2a_combine_v
    tdi.pack_routing = ti.pack_routing
    tdi.fused_metadata_update = mi.fused_metadata_update


def analyze(raw, layers):
    t = raw.double() / 1000.0  # us
    used = raw[:, ENTRY] != 0
    rows = []
    for l in range(1, layers - 1):
        def start(k, l=l):
            return t[k, ENTRY, l][used[k, l]].min().item()

        def mx(k, p, l=l):
            v = t[k, p, l]
            v = v[v > 0]
            return v.max().item()

        p0, p1 = start(PACK), mx(PACK, EXIT)
        d0, d_data, d1 = start(DISP), mx(DISP, 3), mx(DISP, EXIT)
        c0, c_bar, c1 = start(COMB), mx(COMB, 1), mx(COMB, EXIT)
        np0 = start(PACK, l + 1)
        rows.append({
            "pack_routing": p1 - p0,
            "gap pack end -> dispatch start": d0 - p1,
            "dispatch data (start -> last program's stores issued)": d_data - d0,
            "dispatch end barrier (-> last program exits)": d1 - d_data,
            "gap dispatch end -> combine start": c0 - d1,
            "combine start barrier (-> passed)": c_bar - c0,
            "combine pull + reduce (-> last program exits)": c1 - c_bar,
            "gap combine end -> next pack start": np0 - c1,
            "layer = next pack start - pack start": np0 - p0,
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["agv", "a2a"], default="agv")
    ap.add_argument("--tokens", type=int, nargs="+", default=[8, 256])
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    assert args.layers <= L_MAX

    from megatron.core import parallel_state

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    n_stamps = K * P * L_MAX * S_MAX
    stamps = torch.zeros(n_stamps + 64, dtype=torch.int64, device="cuda")
    if not args.plain:
        install(build(f"/tmp/ours_layer_instr_rank{rank}", stamps.data_ptr()))

    from megatron.core.activations import squared_relu
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
    from megatron.core.transformer.moe.token_dispatcher_inference import (
        NVLAllToAllVDispatcher,
        NVLSAllGatherVDispatcher,
    )
    from megatron.core.transformer.transformer_config import TransformerConfig

    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", local_rank))
    parallel_state.initialize_model_parallel(expert_model_parallel_size=world)
    ep_group = parallel_state.get_expert_model_parallel_group()
    disp_type = "nvl_a2a" if args.backend == "a2a" else "nvls"
    cls = NVLAllToAllVDispatcher if args.backend == "a2a" else NVLSAllGatherVDispatcher
    local_experts = EXPERTS // world
    config = TransformerConfig(
        num_layers=1, hidden_size=HIDDEN, ffn_hidden_size=4 * HIDDEN, num_attention_heads=16,
        num_query_groups=2, num_moe_experts=EXPERTS, moe_ffn_hidden_size=4 * HIDDEN,
        moe_router_topk=TOPK, moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True, moe_router_dtype="fp32", moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall", activation_func=squared_relu,
        normalization="RMSNorm", add_bias_linear=False, bf16=True, params_dtype=torch.bfloat16,
        transformer_impl="inference_optimized", expert_model_parallel_size=world,
        expert_tensor_parallel_size=1, use_cpu_initialization=True,
        attention_backend=AttnBackend.local,
        inference_grouped_gemm_backend="trtllm_bf16_routed",
        inference_moe_token_dispatcher_type=disp_type,
        inference_moe_combine_precision="bf16",
    )
    NVLSAllGatherVDispatcher.allocate_buffers(
        per_rank_worst_case_token_count=args.max_tokens, topk=TOPK, hidden_size=HIDDEN,
        tp_ep_group=ep_group, combine_dtype=torch.bfloat16, packed_routing=True)
    kw = dict(num_local_experts=local_experts,
              local_expert_indices=[rank * local_experts + i for i in range(local_experts)],
              config=config, pg_collection=get_default_pg_collection())
    first = cls(runs_metadata_sync=True, **kw)
    rest = cls(runs_metadata_sync=False, **kw)
    rsv = NVLSAllGatherVDispatcher._get_rsv_tensor()
    rsv.zero_()

    lines = []
    for tokens in args.tokens:
        gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
        x = (torch.randn(tokens, HIDDEN, device="cuda", generator=gen) * 0.5).bfloat16()
        ids = torch.rand(tokens, EXPERTS, device="cuda", generator=gen).topk(TOPK, dim=1).indices.long().contiguous()
        probs = torch.rand(tokens, TOPK, device="cuda", generator=gen)

        def layer(d):
            d.routing_map = ids
            d._local_tokens = tokens
            d.token_dispatch(x, probs)
            d.token_combine(rsv)

        def step():
            for i in range(args.layers):
                layer(first if i == 0 else rest)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                step()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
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
            lines.append(f"{mode} backend={args.backend} tokens/rank={tokens} layers={args.layers}: median over "
                         f"{len(per_layer)} replays x {max(1, args.layers - 2)} inner layers; per rank r0..r{world - 1}")
            lines.append(f"  {'graph replay / layers':54s} " + "  ".join(f"{v:7.2f}" for v in allr[:, 0].tolist()) + "  us")
            for i, k in enumerate(keys):
                lines.append(f"  {k:54s} " + "  ".join(f"{v:7.2f}" for v in allr[:, i + 1].tolist()) + "  us")
            if keys:
                idx = [i + 1 for i, k in enumerate(keys) if not k.startswith("layer")]
                lines.append(f"  {'sum of segments (closure check)':54s} " + "  ".join(f"{v:7.2f}" for v in allr[:, idx].sum(1).tolist()) + "  us")
            print("\n".join(lines[-(len(keys) + 3):]), flush=True)
        dist.barrier()
    if rank == 0 and args.out:
        with open(args.out, "a") as f:
            f.write("\n".join(lines) + "\n")
    NVLSAllGatherVDispatcher._delete_buffers()
    from megatron.core.inference.symmetric_memory import SymmetricMemoryManager

    SymmetricMemoryManager.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
