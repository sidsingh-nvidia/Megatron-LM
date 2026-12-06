# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Known-value tests for the hybrid (multicast / unicast) dispatch and combine kernels.

As in test_a2a_v_collectives.py, every rank builds the same global batch from a shared seed and
keeps its own slice, so each rank can compute the expected result for every row.
"""

import pytest
import torch

from tests.unit_tests.inference.test_a2a_v_collectives import (
    _HIDDEN,
    _NUM_LOCAL_EXPERTS,
    _TOPK,
    _local_rows,
    _num_dest_ranks,
    _routing,
)
from tests.unit_tests.test_utilities import Utils

_PER_RANK_MAX_TOKENS = 16


def _pack(routing, probs):
    """TRT-LLM's packed routing: int32 (expert id << 16 | bf16 prob bits); expert -1 stays -1."""
    prob_bits = probs.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    return ((routing.to(torch.int32) << 16) | prob_bits).contiguous()


class TestHybridV:

    @classmethod
    def setup_class(cls):
        Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=Utils.world_size)

    @classmethod
    def teardown_class(cls):
        from megatron.core.inference.symmetric_memory import SymmetricMemoryManager

        SymmetricMemoryManager.destroy()
        Utils.destroy_model_parallel()

    def _require_buffers(self):
        """Return (ep_group, buffers) or skip if NVLink symmetric memory is unavailable."""
        from megatron.core import parallel_state
        from megatron.core.inference.communication.torch_symm_triton import is_device_nvls_capable
        from megatron.core.inference.symmetric_memory import SymmetricMemoryManager

        device = torch.device("cuda", torch.cuda.current_device())
        if not is_device_nvls_capable(device):
            pytest.skip("NVLink symmetric memory requires a Hopper+ GPU (SM >= 9)")
        ep_group = parallel_state.get_expert_model_parallel_group()
        ep_size = torch.distributed.get_world_size(ep_group)
        if ep_size < 2:
            pytest.skip("requires an expert-model-parallel world size >= 2")
        if _TOPK > ep_size * _NUM_LOCAL_EXPERTS:
            pytest.skip("not enough experts for distinct top-k picks")

        global_max = _PER_RANK_MAX_TOKENS * ep_size
        buffers = {}
        for key, width, dtype in (
            ("hidden", _HIDDEN, torch.bfloat16),
            ("routing", _TOPK, torch.int64),
            ("probs", _TOPK, torch.float32),
            ("packed", _TOPK, torch.int32),
            ("partial", _HIDDEN, torch.bfloat16),
            ("meta", None, torch.int32),
        ):
            shape = [ep_size] if width is None else [global_max, width]
            buf = SymmetricMemoryManager.get_buffer(f"test_hyb_{key}", process_group=ep_group)
            if buf.symm_mem_hdl is None:
                pytest.skip(f"symmetric memory unavailable: {buf.init_failure_reason}")
            buffers[key] = buf.maybe_get_tensor(shape, dtype=dtype)
            assert buffers[key]["handle"] is not None
        return ep_group, buffers

    def _batch(self, ep_size, rank, device, seed):
        counts = [2 + (r % 3) for r in range(ep_size)]
        local_tokens, offset, valid = counts[rank], sum(counts[:rank]), sum(counts)
        gen = torch.Generator(device=device).manual_seed(seed)
        full = dict(
            hidden=torch.randn(valid, _HIDDEN, generator=gen, device=device).to(torch.bfloat16),
            routing=_routing(valid, ep_size, gen, device),
            probs=torch.rand(valid, _TOPK, generator=gen, device=device),
            partial=torch.randn(valid, _HIDDEN, generator=gen, device=device).to(torch.bfloat16),
        )
        return local_tokens, offset, valid, full

    def _metadata(self, bufs, local_tokens, device, threshold=None):
        from megatron.core.inference.moe.metadata import fused_metadata_update

        step_metadata = torch.zeros(4, dtype=torch.int32, device=device)
        fused_metadata_update(
            local_tokens=local_tokens,
            local_buf=bufs["meta"]["tensor"],
            symm_mem_hdl=bufs["meta"]["handle"],
            step_metadata=step_metadata,
            multicast_threshold=threshold,
        )
        return step_metadata

    def test_metadata_flag(self):
        """step_metadata[3] = valid_tokens <= threshold, on every rank."""
        ep_group, bufs = self._require_buffers()
        ep_size = torch.distributed.get_world_size(ep_group)
        rank = torch.distributed.get_rank(ep_group)
        device = torch.device("cuda", torch.cuda.current_device())
        local_tokens, _, valid, _ = self._batch(ep_size, rank, device, seed=1)
        for threshold, expected in ((valid, 1), (valid - 1, 0), (-1, 0)):
            step_metadata = self._metadata(bufs, local_tokens, device, threshold)
            assert step_metadata.tolist()[0] == valid
            assert int(step_metadata[3]) == expected
        torch.distributed.barrier(ep_group)

    def _step(self, bufs, ep_group, flags, packed, graph, seed):
        """One dispatch + combine. flags: per-replay list of this rank's multicast flag (0/1);
        with graph, both kernels are captured once and replayed once per flag."""
        from megatron.core.inference.communication.torch_symm_triton import (
            hybrid_combine_v,
            hybrid_dispatch_v,
        )

        ep_size = torch.distributed.get_world_size(ep_group)
        rank = torch.distributed.get_rank(ep_group)
        device = torch.device("cuda", torch.cuda.current_device())
        global_max = _PER_RANK_MAX_TOKENS * ep_size
        local_tokens, offset, valid, full = self._batch(ep_size, rank, device, seed)
        local = _local_rows(full["routing"], rank)
        rows = slice(offset, offset + local_tokens)
        in_hidden = full["hidden"][rows].contiguous()
        in_routing = full["routing"][rows].contiguous()
        in_probs = full["probs"][rows].contiguous()
        in_packed = _pack(in_routing, in_probs)

        step_metadata = self._metadata(bufs, local_tokens, device)
        multicast = step_metadata[3:4]
        recv_hidden = bufs["hidden"]["tensor"].view(global_max, _HIDDEN)
        partial = bufs["partial"]["tensor"].view(global_max, _HIDDEN)
        output = torch.empty(local_tokens, _HIDDEN, dtype=torch.bfloat16, device=device)

        def run():
            if packed:
                hybrid_dispatch_v(
                    bufs["hidden"]["tensor"], bufs["packed"]["tensor"], None,
                    in_hidden, in_packed, None,
                    bufs["hidden"]["handle"], bufs["packed"]["handle"], None,
                    rank_token_offset=step_metadata[1:2], ep_max_tokens=step_metadata[2:3],
                    multicast=multicast, per_rank_max_tokens=_PER_RANK_MAX_TOKENS,
                    num_local_experts=_NUM_LOCAL_EXPERTS,
                )
            else:
                hybrid_dispatch_v(
                    bufs["hidden"]["tensor"], bufs["routing"]["tensor"], bufs["probs"]["tensor"],
                    in_hidden, in_routing, in_probs,
                    bufs["hidden"]["handle"], bufs["routing"]["handle"], bufs["probs"]["handle"],
                    rank_token_offset=step_metadata[1:2], ep_max_tokens=step_metadata[2:3],
                    multicast=multicast, per_rank_max_tokens=_PER_RANK_MAX_TOKENS,
                    num_local_experts=_NUM_LOCAL_EXPERTS,
                )
            # The expert's contract: a zero row for every valid token without a local expert.
            partial[:valid] = torch.where(local.view(-1, 1), full["partial"], 0)
            hybrid_combine_v(
                output, bufs["partial"]["tensor"], bufs["partial"]["handle"],
                in_packed if packed else in_routing,
                rank_token_offset=step_metadata[1:2], ep_max_tokens=step_metadata[2:3],
                multicast=multicast, per_rank_max_tokens=_PER_RANK_MAX_TOKENS,
                num_local_experts=_NUM_LOCAL_EXPERTS,
            )

        cuda_graph = None
        if graph:
            # The metadata kernel ran eagerly above; the graph holds dispatch, fill, combine.
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                run()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            torch.distributed.barrier(ep_group)
            cuda_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph):
                run()

        num_dest = _num_dest_ranks(in_routing, ep_size).view(local_tokens, 1)
        expected = (num_dest * full["partial"][rows].float()).to(torch.bfloat16)
        for flag in flags:
            # NaN sentinels: in unicast mode, holes must stay untouched.
            recv_hidden[:valid] = float("nan")
            multicast.fill_(flag)
            torch.cuda.synchronize()
            torch.distributed.barrier(ep_group)
            cuda_graph.replay() if graph else run()
            torch.cuda.synchronize()
            torch.distributed.barrier(ep_group)

            if packed:
                got = bufs["packed"]["tensor"].view(global_max, _TOPK)[:valid]
                assert torch.equal(got, _pack(full["routing"], full["probs"]))
            else:
                got = bufs["routing"]["tensor"].view(global_max, _TOPK)[:valid]
                assert torch.equal(got, full["routing"])
                got = bufs["probs"]["tensor"].view(global_max, _TOPK)[:valid]
                assert torch.equal(got, full["probs"])
            # Rows routed here arrive in every mode. A row with no expert here is written only
            # when its sender multicast.
            assert torch.equal(recv_hidden[:valid][local], full["hidden"][local])
            if not any(self._all_flags(flag, ep_group)):
                assert bool(torch.isnan(recv_hidden[:valid][~local].float()).all())
            if flag:
                # multimem.ld_reduce accumulates in fp32 but may round 1 bf16 ulp differently.
                torch.testing.assert_close(output, expected, atol=0, rtol=2**-7)
            else:
                # Pull: fixed-order fp32 sum, exact for m identical partials.
                assert torch.equal(output, expected)
        torch.distributed.barrier(ep_group)

    @staticmethod
    def _all_flags(flag, ep_group):
        flags = [None] * torch.distributed.get_world_size(ep_group)
        torch.distributed.all_gather_object(flags, flag, group=ep_group)
        return flags

    @pytest.mark.parametrize("packed", [False, True])
    @pytest.mark.parametrize("mode", ["unicast", "multicast", "mixed"])
    def test_dispatch_and_combine(self, mode, packed):
        """Forced modes; 'mixed' multicasts on rank 0 only (modes need no agreement)."""
        ep_group, bufs = self._require_buffers()
        rank = torch.distributed.get_rank(ep_group)
        flag = {"unicast": 0, "multicast": 1, "mixed": int(rank == 0)}[mode]
        self._step(bufs, ep_group, [flag], packed=packed, graph=False, seed=11)

    @pytest.mark.parametrize("packed", [False, True])
    def test_switch_inside_cuda_graph(self, packed):
        """One captured graph runs both modes: the flag is read on device at every replay."""
        ep_group, bufs = self._require_buffers()
        self._step(bufs, ep_group, [0, 1, 0, 1], packed=packed, graph=True, seed=23)
