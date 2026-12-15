"""nvl_hybrid mode rules under balanced and lopsided token counts (communication only).

Drives NVLHybridDispatcher as the server does (TRT-LLM packed routing, bf16 combine buffer;
layer 1 runs the per-step metadata kernel, which reads the mode parameters), at Nemotron 3 Ultra's
MoE shape (dispatched hidden 2048, 512 experts, top-22), with per-rank token counts from a pattern:
  balanced      every rank holds --tokens
  lopsided      the first --heavy-ranks ranks (one engine's sequence-parallel ranks: TP of them)
                hold --tokens each, every other rank 1 token (an EP dummy step), as a prefill
                pool's step when one engine prefills
  rho           rank 0 holds rho x the mean of --tokens per rank, the others split the rest
One CUDA graph of --layers layers is captured per pattern and token count; the rules are switched
between replays by rewriting the device mode-parameter tensor (no recapture):
  global        the EP-wide count vs the thresholds (the default nvl_hybrid)
  local         'global' or the heavy-sender rule (per-rank flags)
  multicast     always multicast dispatch + in-switch reduce combine
  unicast       always unicast dispatch + pull combine
Reported: us per MoE layer (replay / layers, max over ranks, median over replays) and the flags
each rank chose (dispatch, combine), read back after a replay.

One process per GPU over the whole job (run_hybrid_rule_bench.sh), e.g. 8 nodes = EP32:
    python3 inference-bench/microbench/hybrid_rule_bench.py --pattern lopsided --heavy-ranks 8 \\
        --tokens 64 256 1024
"""

import argparse
import os
import statistics

import torch
import torch.distributed as dist

EXPERTS, TOPK, HIDDEN = 512, 22, 2048
RULES = ("global", "local", "multicast", "unicast")


def counts_for(pattern, tokens, ep, heavy_ranks, rho):
    if pattern == "balanced":
        return [tokens] * ep
    if pattern == "lopsided":
        return [tokens if r < heavy_ranks else 1 for r in range(ep)]
    total = tokens * ep
    heavy = min(total, int(round(rho * tokens)))
    rest = total - heavy
    return [heavy] + [rest // (ep - 1) + (1 if r < rest % (ep - 1) else 0) for r in range(ep - 1)]


def routing(n, skew, gen):
    """[n, TOPK] distinct global expert ids. skew 0: uniform; skew s > 0: experts drawn with
    probability proportional to rank^-s over one fixed random ranking of the experts (the same on
    every rank), i.e. a few hot experts, as real routing has."""
    if skew <= 0:
        return torch.rand(n, EXPERTS, device="cuda", generator=gen).topk(TOPK, dim=1).indices.long().contiguous()
    order = torch.randperm(EXPERTS, device="cuda", generator=torch.Generator(device="cuda").manual_seed(7))
    weights = torch.empty(EXPERTS, device="cuda")
    weights[order] = torch.arange(1, EXPERTS + 1, device="cuda", dtype=torch.float32) ** -skew
    return torch.multinomial(weights.expand(n, -1), TOPK, replacement=False, generator=gen).long().contiguous()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", choices=["balanced", "lopsided", "rho"], default="lopsided")
    ap.add_argument("--tokens", type=int, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--heavy-ranks", type=int, default=1)
    ap.add_argument("--rho", type=float, default=2.0)
    ap.add_argument("--max-tokens", type=int, default=1024, help="per-rank worst case (buffers)")
    ap.add_argument("--threshold", type=int, default=1024)
    ap.add_argument("--combine-threshold", type=int, default=None)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--skew", type=float, default=0.0,
                    help="Zipf exponent of expert popularity (0: uniform routing)")
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    from megatron.core import parallel_state  # import before NCCL init (DeepEP's NCCL check)

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", local_rank))
    parallel_state.initialize_model_parallel(expert_model_parallel_size=world)
    ep_group = parallel_state.get_expert_model_parallel_group()

    from megatron.core.activations import squared_relu
    from megatron.core.inference.moe.metadata import (
        ALWAYS_MULTICAST,
        ALWAYS_UNICAST,
        destination_probability,
        hybrid_mode_params,
    )
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
    from megatron.core.transformer.moe.token_dispatcher_inference import (
        NVLHybridDispatcher,
        NVLSAllGatherVDispatcher,
    )
    from megatron.core.transformer.transformer_config import TransformerConfig

    combine_t = args.threshold if args.combine_threshold is None else args.combine_threshold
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
        inference_moe_token_dispatcher_type="nvl_hybrid",
        inference_moe_combine_precision="bf16",
        inference_moe_hybrid_threshold=args.threshold,
        inference_moe_hybrid_combine_threshold=combine_t,
        inference_moe_hybrid_rule="local",
    )
    NVLSAllGatherVDispatcher.allocate_buffers(
        per_rank_worst_case_token_count=args.max_tokens, topk=TOPK, hidden_size=HIDDEN,
        tp_ep_group=ep_group, combine_dtype=torch.bfloat16, packed_routing=True)
    local_experts = EXPERTS // world
    kw = dict(num_local_experts=local_experts,
              local_expert_indices=[rank * local_experts + i for i in range(local_experts)],
              config=config, pg_collection=get_default_pg_collection())
    first = NVLHybridDispatcher(runs_metadata_sync=True, **kw)
    rest = NVLHybridDispatcher(runs_metadata_sync=False, **kw)
    mode_params = first._mode_params()  # device tensor the metadata kernel reads each step
    q = destination_probability(EXPERTS, TOPK, world)
    rule_params = {
        "global": hybrid_mode_params(args.threshold, combine_t),
        "local": hybrid_mode_params(args.threshold, combine_t, local_rule=True, dest_prob=q),
        "multicast": hybrid_mode_params(ALWAYS_MULTICAST, ALWAYS_MULTICAST),
        "unicast": hybrid_mode_params(ALWAYS_UNICAST, ALWAYS_UNICAST),
    }
    rsv = NVLSAllGatherVDispatcher._get_rsv_tensor()
    rsv.zero_()
    if rank == 0:
        print(f"nvl_hybrid rules, EP{world}, pattern={args.pattern} heavy_ranks={args.heavy_ranks} rho={args.rho} "
              f"skew={args.skew} (uniform: {(world - 1) * q + 1:.1f} destination ranks per token incl. own) "
              f"thresholds=({args.threshold}, {combine_t}) q={q:.3f}; us per MoE layer (max over ranks, "
              f"median of {args.iters} replays of {args.layers} layers)", flush=True)

    rows = []
    for tokens in args.tokens:
        counts = counts_for(args.pattern, tokens, world, args.heavy_ranks, args.rho)
        assert max(counts) <= args.max_tokens, f"raise --max-tokens to {max(counts)}"
        n = counts[rank]
        gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
        x = (torch.randn(n, HIDDEN, device="cuda", generator=gen) * 0.5).bfloat16()
        ids = routing(n, args.skew, gen)
        probs = torch.rand(n, TOPK, device="cuda", generator=gen)
        # Routing statistics over all ranks: distinct destination ranks per token, and the rows
        # each rank receives (a token counts once per destination rank).
        dest = torch.zeros(n, world, dtype=torch.bool, device="cuda")
        dest.scatter_(1, ids // local_experts, True)
        stats = torch.stack([dest.sum(1).float().sum(), torch.tensor(float(n), device="cuda")])
        recv = dest.sum(0).float()
        dist.all_reduce(stats)
        dist.all_reduce(recv)
        mean_dest = (stats[0] / stats[1].clamp(min=1)).item()
        hot_share = (recv.max() / recv.mean().clamp(min=1e-9)).item()

        def layer(d):
            d.routing_map = ids
            d._local_tokens = n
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
        res, flags = {}, {}
        for rule in RULES:
            mode_params.copy_(torch.tensor(rule_params[rule], dtype=torch.int32))
            for _ in range(3):
                graph.replay()
            times = []
            for _ in range(args.iters):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                dist.barrier()
                a.record()
                graph.replay()
                b.record()
                torch.cuda.synchronize()
                times.append(a.elapsed_time(b) * 1000.0 / args.layers)
            res[rule] = times
            flags[rule] = NVLSAllGatherVDispatcher._step_metadata[3:5].tolist()
        del graph
        local_t = torch.tensor([res[r] for r in RULES], device="cuda")
        allt = [torch.empty_like(local_t) for _ in range(world)]
        dist.all_gather(allt, local_t)
        allf = [None] * world
        dist.all_gather_object(allf, flags)
        if rank == 0:
            worst = torch.stack(allt).max(0).values.cpu()
            meds = {r: statistics.median(worst[i].tolist()) for i, r in enumerate(RULES)}
            heavy_rows = sum(c for c in counts if c > 1)
            mc = {r: sum(1 for f in allf if f[r][0]) for r in RULES}
            print(f"  tokens={tokens:5d} counts[max={max(counts)}, sum={sum(counts)}]: "
                  + " | ".join(f"{r} {meds[r]:7.2f}" for r in RULES)
                  + f" | local/global {meds['local'] / meds['global']:.3f}"
                  + f" | ranks multicasting dispatch: global {mc['global']}, local {mc['local']}"
                  + f" | dest ranks/token {mean_dest:.1f}, hottest rank {hot_share:.2f}x mean rows",
                  flush=True)
            for r in RULES:
                rows.append((args.pattern, world, args.heavy_ranks, args.rho, args.skew, tokens, max(counts),
                             sum(counts), r, meds[r], mc[r], round(mean_dest, 2), round(hot_share, 3)))
        dist.barrier()
    if rank == 0 and args.csv:
        new = not os.path.exists(args.csv)
        with open(args.csv, "a") as f:
            if new:
                f.write("pattern,ep,heavy_ranks,rho,skew,tokens,max_count,sum_count,rule,us_per_layer,"
                        "ranks_multicasting,dest_ranks_per_token,hottest_rank_rows_vs_mean\n")
            for r in rows:
                f.write(",".join(str(c) for c in r) + "\n")
    NVLSAllGatherVDispatcher._delete_buffers()
    from megatron.core.inference.symmetric_memory import SymmetricMemoryManager

    SymmetricMemoryManager.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
