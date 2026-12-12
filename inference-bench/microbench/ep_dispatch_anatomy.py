"""Anatomy of MoE expert-parallel dispatch + combine: where the time goes, ours vs DeepEP.

Hypothesis under test: our NVLink dispatchers (multicast all-gather 'agv', unicast all-to-all
'a2a') are fast not because of multicast vs unicast but because a token's destination address is
fixed for the whole step: one metadata kernel per step exchanges each rank's token count and
every MoE layer reuses the offsets, whatever the routing. DeepEP derives the receive layout from
each layer's routing: count tokens per rank and expert, exchange the counts, allocate a slot per
(token, destination rank) with atomics, and copy the received tokens into a compact tensor once
the counts are known.

Every variant below uses the libraries unmodified. A variant is a CUDA graph of one step's L MoE
layers, timed per replay; the per-layer time is the replay time / L, so a once-per-step cost is
amortized over the step's layers exactly as in the server.

  ours (--backend agv | a2a), through the server's dispatcher classes, TRT-LLM packed routing:
    step        L x (dispatch + combine); layer 1 runs the per-step metadata kernel (as served)
    nometa      L x (dispatch + combine), no layer runs the metadata kernel
    dispatch    L x dispatch (layer 1 with metadata)
    combine     L x combine alone (after one dispatch)
    meta        the metadata kernel alone, L calls (per-call time)
  DeepEP (--backend deepep), deep_ep.EPBuffer as the server's DeepEPDispatcher calls it
  (do_expand=False, do_cpu_sync=False):
    step        L x (fresh dispatch + combine): each layer computes its layout from its routing
    cached      L x (cached dispatch + combine): dispatch reuses one layout handle (DeepEP's
                cached mode: no notify warps, slot indices reused), so step - cached is the
                critical-path cost of DeepEP's per-layer destination calculation
    dispatch    L x fresh dispatch
    dispatch_cached  L x cached dispatch

--hidden-bytes tiny shrinks each token to 256 bf16 values (512 B, the smallest DeepEP accepts): data movement becomes
negligible and what remains is per-call fixed cost plus per-token bookkeeping.

Run one process per GPU; the EP group is every rank (run_ep_dispatch_anatomy.sh):
    python3 inference-bench/microbench/ep_dispatch_anatomy.py --backend deepep --model ultra \\
        --tokens 1 8 64 512
"""

import argparse
import os
import statistics

import torch
import torch.distributed as dist

MODELS = {
    # MoE dims: dispatched hidden (Ultra: latent), experts, top-k; MoE layers per step.
    "ultra": dict(hidden=2048, experts=512, topk=22,
                  pattern=("MEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*"
                           "EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME")),
    "nano": dict(hidden=2688, experts=128, topk=6,
                 pattern="MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"),
}
TINY_HIDDEN = 256  # DeepEP needs hidden % 256 == 0


def routing(tokens, experts, topk, gen):
    ids = torch.rand(tokens, experts, device="cuda", generator=gen).topk(topk, dim=1).indices
    probs = torch.rand(tokens, topk, device="cuda", generator=gen)
    return ids.long().contiguous(), (probs / probs.sum(1, keepdim=True)).contiguous()


def time_graph(body, iters, warmup):
    """Capture body() once into a CUDA graph; per-replay times (ms)."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            body()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    for _ in range(warmup):
        graph.replay()
    events = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        dist.barrier()  # every rank starts the replay together
        a.record()
        graph.replay()
        b.record()
        events.append((a, b))
    torch.cuda.synchronize()
    del graph
    return [a.elapsed_time(b) for a, b in events]


def ours_variants(args, m, tokens, hidden, ep_group, rank, world, L):
    from megatron.core import parallel_state  # noqa: F401
    from megatron.core.activations import squared_relu
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
    from megatron.core.transformer.moe.token_dispatcher_inference import (
        NVLAllToAllVDispatcher,
        NVLSAllGatherVDispatcher,
    )
    from megatron.core.transformer.transformer_config import TransformerConfig

    disp_type = "nvl_a2a" if args.backend == "a2a" else "nvls"
    cls = NVLAllToAllVDispatcher if args.backend == "a2a" else NVLSAllGatherVDispatcher
    local_experts = m["experts"] // world
    config = TransformerConfig(
        num_layers=1, hidden_size=hidden, ffn_hidden_size=4 * hidden, num_attention_heads=16,
        num_query_groups=2, num_moe_experts=m["experts"], moe_ffn_hidden_size=4 * hidden,
        moe_router_topk=m["topk"], moe_router_score_function="sigmoid",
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
    NVLSAllGatherVDispatcher._delete_buffers()
    NVLSAllGatherVDispatcher.allocate_buffers(
        per_rank_worst_case_token_count=args.max_tokens, topk=m["topk"], hidden_size=hidden,
        tp_ep_group=ep_group, combine_dtype=torch.bfloat16, packed_routing=True)
    kw = dict(num_local_experts=local_experts,
              local_expert_indices=[rank * local_experts + i for i in range(local_experts)],
              config=config, pg_collection=get_default_pg_collection())
    first = cls(runs_metadata_sync=True, **kw)  # layer 1: runs the per-step metadata kernel
    rest = cls(runs_metadata_sync=False, **kw)
    gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
    x = (torch.randn(tokens, hidden, device="cuda", generator=gen) * 0.5).bfloat16()
    ids, probs = routing(tokens, m["experts"], m["topk"], gen)
    rsv = NVLSAllGatherVDispatcher._get_rsv_tensor()
    rsv.zero_()

    def layer(d, combine=True):
        d.routing_map = ids
        d._local_tokens = tokens
        d.token_dispatch(x, probs)
        if combine:
            d.token_combine(rsv)

    out = {}
    out["step"] = time_graph(lambda: [layer(first if i == 0 else rest) for i in range(L)],
                             args.iters, args.warmup)
    out["nometa"] = time_graph(lambda: [layer(rest) for _ in range(L)], args.iters, args.warmup)
    out["dispatch"] = time_graph(
        lambda: [layer(first if i == 0 else rest, combine=False) for i in range(L)],
        args.iters, args.warmup)
    layer(first)  # leave a dispatched layer behind for the combine-only variant
    out["combine"] = time_graph(lambda: [first.token_combine(rsv) for _ in range(L)],
                                args.iters, args.warmup)
    out["meta"] = time_graph(lambda: [first.update_metadata(tokens) for _ in range(L)],
                             args.iters, args.warmup)
    NVLSAllGatherVDispatcher._delete_buffers()
    return out


_DEEPEP = {}


def deepep_variants(args, m, tokens, hidden, ep_group, rank, world, L):
    from deep_ep import EPBuffer

    key = hidden
    if key not in _DEEPEP:
        os.environ.setdefault("EP_DISABLE_GIN", "1")
        buf = EPBuffer(ep_group, num_max_tokens_per_rank=args.max_tokens, hidden=hidden,
                       num_topk=m["topk"], allow_hybrid_mode=False, explicitly_destroy=True)
        sms = args.deepep_sms or buf.get_theoretical_num_sms(m["experts"], m["topk"])
        t = torch.tensor([sms], dtype=torch.int32, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=ep_group)
        _DEEPEP[key] = (buf, int(t.item()))
    buf, sms = _DEEPEP[key]
    gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
    x = (torch.randn(tokens, hidden, device="cuda", generator=gen) * 0.5).bfloat16()
    ids, probs = routing(tokens, m["experts"], m["topk"], gen)
    common = dict(num_max_tokens_per_rank=args.max_tokens, num_sms=sms, do_cpu_sync=False,
                  do_expand=False)

    def fresh():
        return buf.dispatch(x, topk_idx=ids, topk_weights=probs, num_experts=m["experts"], **common)

    # One layout handle for the cached variants (same routing as the fresh ones).
    _, _, _, handle0, _ = fresh()
    torch.cuda.synchronize()

    def cached():
        return buf.dispatch(x, handle=handle0, topk_weights=probs, num_sms=sms, do_cpu_sync=False,
                            do_expand=False)

    def layer(dispatch, combine=True):
        recv_x, _, _, handle, _ = dispatch()
        if combine:
            buf.combine(recv_x, handle=handle)

    out = {}
    out["step"] = time_graph(lambda: [layer(fresh) for _ in range(L)], args.iters, args.warmup)
    out["cached"] = time_graph(lambda: [layer(cached) for _ in range(L)], args.iters, args.warmup)
    out["dispatch"] = time_graph(lambda: [layer(fresh, False) for _ in range(L)],
                                 args.iters, args.warmup)
    out["dispatch_cached"] = time_graph(lambda: [layer(cached, False) for _ in range(L)],
                                        args.iters, args.warmup)
    if rank == 0 and tokens == args.tokens[0]:
        print(f"  deepep num_sms={sms}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["agv", "a2a", "deepep"], required=True)
    ap.add_argument("--model", choices=list(MODELS), default="ultra")
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    ap.add_argument("--max-tokens", type=int, default=1024,
                    help="per-rank worst-case tokens the buffers are sized for (both libraries)")
    ap.add_argument("--hidden-bytes", choices=["full", "tiny"], default="full")
    ap.add_argument("--layers", type=int, default=0, help="MoE layers per step (0: the model's)")
    ap.add_argument("--deepep-sms", type=int, default=0, help="0: DeepEP's own estimate (as served)")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    # Import DeepEP (via megatron) before NCCL init, as the server does: its duplicate-NCCL check
    # otherwise trips over the NCCL net plugin that init loads.
    from megatron.core import parallel_state

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", rank=rank, world_size=world,
                            device_id=torch.device("cuda", local_rank))

    parallel_state.initialize_model_parallel(expert_model_parallel_size=world)
    ep_group = parallel_state.get_expert_model_parallel_group()
    m = MODELS[args.model]
    L = args.layers or m["pattern"].count("E")
    hidden = m["hidden"] if args.hidden_bytes == "full" else TINY_HIDDEN
    if rank == 0:
        print(f"backend={args.backend} model={args.model} EP{world} hidden={hidden} experts={m['experts']} "
              f"top-{m['topk']} L={L} max_tokens={args.max_tokens}; us per MoE layer "
              f"(replay / L; per iteration the max over ranks, then median [p10, p90] over iterations)",
              flush=True)
    rows = []
    for tokens in args.tokens:
        fn = deepep_variants if args.backend == "deepep" else ours_variants
        res = fn(args, m, tokens, hidden, ep_group, rank, world, L)
        names = list(res)
        local = torch.tensor([res[n] for n in names], device="cuda")  # [variants, iters]
        gathered = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(gathered, local)
        if rank == 0:
            worst = torch.stack(gathered).max(0).values.cpu() * 1000.0 / L  # us per layer
            line = []
            for i, n in enumerate(names):
                v = sorted(worst[i].tolist())
                med, p10, p90 = statistics.median(v), v[len(v) // 10], v[(9 * len(v)) // 10]
                line.append(f"{n} {med:7.2f} [{p10:.2f}, {p90:.2f}]")
                rows.append((args.backend, args.model, world, hidden, L, tokens, n, med, p10, p90))
            print(f"  tokens/rank={tokens:5d}: " + " | ".join(line), flush=True)
        dist.barrier()
    if rank == 0 and args.csv:
        new = not os.path.exists(args.csv)
        with open(args.csv, "a") as f:
            if new:
                f.write("backend,model,ep,hidden,layers,tokens_per_rank,variant,us_per_layer_median,p10,p90\n")
            for r in rows:
                f.write(",".join(str(c) for c in r) + "\n")
    for buf, _ in _DEEPEP.values():
        buf.destroy()
    if args.backend != "deepep":
        from megatron.core.inference.symmetric_memory import SymmetricMemoryManager

        SymmetricMemoryManager.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
