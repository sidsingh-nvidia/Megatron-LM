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

    def _metadata(self, bufs, local_tokens, device, mode_params=None):
        from megatron.core.inference.moe.metadata import (
            HYBRID_STEP_METADATA_LEN,
            fused_metadata_update,
        )

        step_metadata = torch.zeros(HYBRID_STEP_METADATA_LEN, dtype=torch.int32, device=device)
        fused_metadata_update(
            local_tokens=local_tokens,
            local_buf=bufs["meta"]["tensor"],
            symm_mem_hdl=bufs["meta"]["handle"],
            step_metadata=step_metadata,
            mode_params=(
                None
                if mode_params is None
                else torch.tensor(mode_params, dtype=torch.int32, device=device)
            ),
        )
        return step_metadata

    def test_metadata_flags_global(self):
        """'global': step_metadata[3] / [4] = valid_tokens <= dispatch / combine threshold."""
        from megatron.core.inference.moe.metadata import hybrid_mode_params

        ep_group, bufs = self._require_buffers()
        ep_size = torch.distributed.get_world_size(ep_group)
        rank = torch.distributed.get_rank(ep_group)
        device = torch.device("cuda", torch.cuda.current_device())
        local_tokens, _, valid, _ = self._batch(ep_size, rank, device, seed=1)
        for d_threshold, c_threshold, expected in (
            (valid, valid, [1, 1]),
            (valid - 1, valid, [0, 1]),
            (valid, valid - 1, [1, 0]),
            (-1, -1, [0, 0]),
        ):
            params = hybrid_mode_params(d_threshold, c_threshold)
            step_metadata = self._metadata(bufs, local_tokens, device, params)
            assert step_metadata.tolist()[0] == valid
            assert step_metadata.tolist()[3:5] == expected
        torch.distributed.barrier(ep_group)

    @staticmethod
    def _count_vectors(ep_size):
        """Balanced, lopsided, all-on-one-rank, ties and empty-rank token counts."""
        return [
            [64] * ep_size,
            [512] + [64] * (ep_size - 1),
            [2048] + [0] * (ep_size - 1),
            [8 * (r + 1) for r in range(ep_size)],
            [300, 300] + [10] * (ep_size - 2),
            [0] * (ep_size - 1) + [1000],
            [1] * ep_size,
            [4096 // (r + 1) for r in range(ep_size)],
        ]

    def test_metadata_flags_match_reference(self):
        """Every rank's flags equal the host reference (hybrid_mode_flags) for random mode
        parameters, including the 'local' and 'global_imbalance' rules, on balanced and
        lopsided count vectors."""
        import random

        from megatron.core.inference.moe.metadata import (
            destination_probability,
            hybrid_mode_flags,
            hybrid_mode_params,
        )

        ep_group, bufs = self._require_buffers()
        ep_size = torch.distributed.get_world_size(ep_group)
        rank = torch.distributed.get_rank(ep_group)
        device = torch.device("cuda", torch.cuda.current_device())
        rng = random.Random(7)  # identical on every rank
        q = destination_probability(512, 22, ep_size)
        u = (ep_size - 1) * q
        param_sets = [
            hybrid_mode_params(1024, 1024),
            hybrid_mode_params(1024, 1024, local_rule=True, dest_prob=q),
            hybrid_mode_params(
                int(1024 * (1 - u / ep_size)), int(2048 * (1 - u / ep_size)), u, u, False, q
            ),
            hybrid_mode_params(-1, -1, local_rule=True, dest_prob=q),
        ]
        for _ in range(12):
            param_sets.append(
                hybrid_mode_params(
                    rng.randint(-1, 4096),
                    rng.randint(-1, 4096),
                    rng.choice([0.0, rng.uniform(0, ep_size)]),
                    rng.choice([0.0, rng.uniform(0, ep_size)]),
                    rng.random() < 0.6,
                    rng.random(),
                )
            )
        checked = 0
        for counts in self._count_vectors(ep_size):
            for params in param_sets:
                step_metadata = self._metadata(bufs, counts[rank], device, params)
                got = tuple(step_metadata.tolist()[3:5])
                assert step_metadata.tolist()[0] == sum(counts)
                assert step_metadata.tolist()[2] == max(counts)
                assert got == hybrid_mode_flags(params, counts, rank), (counts, params, got)
                checked += 1
        assert checked == len(self._count_vectors(ep_size)) * len(param_sets)
        torch.distributed.barrier(ep_group)

    def test_local_rule_lopsided(self):
        """'local' on an all-on-one-rank step: the heavy sender multicasts, the idle ranks do
        not; balanced steps above the threshold unicast everywhere, as 'global' does."""
        from megatron.core.inference.moe.metadata import (
            destination_probability,
            hybrid_mode_params,
        )

        ep_group, bufs = self._require_buffers()
        ep_size = torch.distributed.get_world_size(ep_group)
        rank = torch.distributed.get_rank(ep_group)
        device = torch.device("cuda", torch.cuda.current_device())
        q = destination_probability(512, 22, ep_size)
        params = hybrid_mode_params(16, 16, local_rule=True, dest_prob=q)
        lopsided = [4096] + [0] * (ep_size - 1)
        flags = self._metadata(bufs, lopsided[rank], device, params).tolist()[3:5]
        assert flags == ([1, 1] if rank == 0 else [0, 0])
        flags = self._metadata(bufs, 512, device, params).tolist()[3:5]
        assert flags == [0, 0]
        # Equal counts decide alike (an engine's sequence-parallel ranks): with half the ranks
        # tied at the heavy count, every heavy rank gets the same flags.
        tied = [4096 if r < ep_size // 2 else 1 for r in range(ep_size)]
        flags = self._metadata(bufs, tied[rank], device, params).tolist()[3:5]
        gathered = [None] * ep_size
        torch.distributed.all_gather_object(gathered, (tied[rank], tuple(flags)), group=ep_group)
        heavy_flags = {f for c, f in gathered if c == 4096}
        assert len(heavy_flags) == 1, gathered
        torch.distributed.barrier(ep_group)

    def _step(self, bufs, ep_group, flags, packed, graph, seed):
        """One dispatch + combine. flags: per-replay list of this rank's flags, an int (dispatch
        and combine alike) or a (dispatch_multicast, combine_reduce) pair; with graph, both
        kernels are captured once and replayed once per entry."""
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
        combine_reduce = step_metadata[4:5]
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
                multicast=combine_reduce, per_rank_max_tokens=_PER_RANK_MAX_TOKENS,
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
            d_flag, c_flag = flag if isinstance(flag, tuple) else (flag, flag)
            # NaN sentinels: in unicast mode, holes must stay untouched.
            recv_hidden[:valid] = float("nan")
            multicast.fill_(d_flag)
            combine_reduce.fill_(c_flag)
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
            if not any(self._all_flags(d_flag, ep_group)):
                assert bool(torch.isnan(recv_hidden[:valid][~local].float()).all())
            if c_flag:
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
    @pytest.mark.parametrize(
        "mode", ["unicast", "multicast", "mixed", "split", "local_heavy", "dispatch_only"]
    )
    def test_dispatch_and_combine(self, mode, packed):
        """Forced modes; modes need no agreement across ranks or between the two kernels.
        'mixed': rank 0 multicasts and reduces in the switch, the others unicast and pull.
        'split': rank 0 multicasts its dispatch, rank 1 reduces its combine in the switch.
        'local_heavy': the first half of the ranks (the 'local' rule's heavy senders) multicast
        and reduce. 'dispatch_only': every rank multicasts its dispatch and pulls."""
        ep_group, bufs = self._require_buffers()
        rank = torch.distributed.get_rank(ep_group)
        ep_size = torch.distributed.get_world_size(ep_group)
        flag = {
            "unicast": (0, 0),
            "multicast": (1, 1),
            "mixed": (int(rank == 0), int(rank == 0)),
            "split": (int(rank == 0), int(rank == 1)),
            "local_heavy": (int(rank < ep_size // 2), int(rank < ep_size // 2)),
            "dispatch_only": (1, 0),
        }[mode]
        self._step(bufs, ep_group, [flag], packed=packed, graph=False, seed=11)

    @pytest.mark.parametrize("packed", [False, True])
    def test_switch_inside_cuda_graph(self, packed):
        """One captured graph runs both modes: the flag is read on device at every replay."""
        ep_group, bufs = self._require_buffers()
        rank = torch.distributed.get_rank(ep_group)
        self._step(
            bufs,
            ep_group,
            [0, 1, (int(rank == 0), int(rank == 1)), (1, 0), (0, 1), 0],
            packed=packed,
            graph=True,
            seed=23,
        )
