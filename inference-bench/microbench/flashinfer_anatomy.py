"""FlashInfer one-sided NVLink MoE all-to-all (TRT-LLM MoeAlltoAll), called as vLLM calls it.

vLLM 0.32's --all2all-backend flashinfer_nvlink_one_sided
(FlashInferNVLinkOneSidedPrepareAndFinalize + FlashInferNVLinkOneSidedManager) runs per MoE layer:
  MoeAlltoAll.dispatch(token_selected_experts=topk_ids (int32), input_payloads=[x, topk_ids,
      topk_weights], runtime_max_tokens_per_rank, invalid_token_expert_id=-1,
      expert_id_payload_index=1)
      -> prepare-dispatch kernel, dispatch kernel, sanitize-expert-ids kernel
  MoeAlltoAll.combine(payload=expert output [ep, runtime_max, hidden], runtime_max_tokens_per_rank,
      output=out)  (payload not in the workspace)
      -> prepare-combine kernel (copies the payload into the workspace), combine kernel
BF16 activations (Ultra's MoE: dispatched hidden 2048, 512 experts, top-22).

Variants (CUDA graph of L layers; per layer = replay / L, max over ranks):
  vllm       exactly the above
  ws         combine from a workspace-backed payload (get_combine_payload_tensor_in_workspace,
             payload_in_workspace=True): FlashInfer's own zero-copy switch, no prepare-combine copy
  ws_nosan   ws without the sanitize kernel (invalid_token_expert_id=None)

Run one process per GPU inside the vLLM image (run_flashinfer_anatomy.sh).
"""

import argparse
import os
import statistics

import torch
import torch.distributed as dist

EXPERTS, TOPK, HIDDEN = 512, 22, 2048


class Communicator:
    """vLLM's mnnvl_compat.CustomCommunicator: FlashInfer's MNNVL handle exchange over a CPU group."""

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


def time_graph(body, iters, warmup):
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
    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        dist.barrier()
        a.record()
        graph.replay()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b) * 1000.0)
    del graph
    return times


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 64, 256, 1024])
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    from flashinfer.comm import Mapping
    from flashinfer.comm.mnnvl import MnnvlConfig
    from flashinfer.comm.trtllm_moe_alltoall import MoeAlltoAll, moe_a2a_get_workspace_size_per_rank

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", local_rank))
    cpu_group = dist.new_group(list(range(world)), backend="gloo")

    # As FlashInferNVLinkOneSidedManager.initialize: x (bf16), int32 ids, fp32 weights.
    dispatch_bytes = HIDDEN * 2 + TOPK * 4 + TOPK * 4
    ws_size = moe_a2a_get_workspace_size_per_rank(
        ep_size=world, max_num_tokens=args.max_tokens,
        total_dispatch_payload_size_per_token=dispatch_bytes,
        combine_payload_size_per_token=HIDDEN * 2)
    mapping = Mapping(world, rank, torch.cuda.device_count(), tp_size=world, moe_ep_size=world)
    torch.cuda.empty_cache()
    a2a = MoeAlltoAll(mapping=mapping, max_num_tokens=args.max_tokens, top_k=TOPK, num_experts=EXPERTS,
                      workspace_size_per_rank=ws_size,
                      mnnvl_config=MnnvlConfig(comm_backend=Communicator(cpu_group)))
    dist.barrier()
    if rank == 0:
        print(f"FlashInfer MoeAlltoAll EP{world} hidden={HIDDEN} experts={EXPERTS} top-{TOPK} L={args.layers} "
              f"max_tokens={args.max_tokens}; us per MoE layer (replay / L, max over ranks): median [p10, p90]",
              flush=True)
    rows = []
    for tokens in args.tokens:
        gen = torch.Generator(device="cuda").manual_seed(1000 + rank)
        x = (torch.randn(tokens, HIDDEN, device="cuda", generator=gen) * 0.5).bfloat16()
        ids = torch.rand(tokens, EXPERTS, device="cuda", generator=gen).topk(TOPK, dim=1).indices.int().contiguous()
        w = torch.rand(tokens, TOPK, device="cuda", generator=gen)
        expert_out = torch.zeros(world, tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)

        def layer(variant):
            a2a.dispatch(token_selected_experts=ids, input_payloads=[x, ids, w],
                         runtime_max_tokens_per_rank=tokens,
                         invalid_token_expert_id=None if variant == "ws_nosan" else -1,
                         expert_id_payload_index=1)
            if variant == "vllm":
                a2a.combine(payload=expert_out, runtime_max_tokens_per_rank=tokens, output=out)
            else:
                payload = a2a.get_combine_payload_tensor_in_workspace(tokens, HIDDEN, torch.bfloat16)
                a2a.combine(payload=payload, runtime_max_tokens_per_rank=tokens, payload_in_workspace=True,
                            output=out)

        res = {}
        for variant in ("vllm", "ws", "ws_nosan"):
            res[variant] = time_graph(lambda: [layer(variant) for _ in range(args.layers)], args.iters, args.warmup)
        local = torch.tensor([res[v] for v in res], device="cuda")
        allr = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(allr, local)
        if rank == 0:
            worst = torch.stack(allr).max(0).values.cpu() / args.layers
            parts = []
            for i, v in enumerate(res):
                s = sorted(worst[i].tolist())
                med, p10, p90 = statistics.median(s), s[len(s) // 10], s[(9 * len(s)) // 10]
                parts.append(f"{v} {med:7.2f} [{p10:.2f}, {p90:.2f}]")
                rows.append(("flashinfer", world, HIDDEN, args.layers, tokens, v, med, p10, p90))
            print(f"  tokens/rank={tokens:5d}: " + " | ".join(parts), flush=True)
        dist.barrier()
    if rank == 0 and args.csv:
        new = not os.path.exists(args.csv)
        with open(args.csv, "a") as f:
            if new:
                f.write("backend,ep,hidden,layers,tokens_per_rank,variant,us_per_layer_median,p10,p90\n")
            for r in rows:
                f.write(",".join(str(c) for c in r) + "\n")
    del a2a
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
