# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Vendored from NVIDIA Megatron-LM (Apache-2.0),
#   https://github.com/NVIDIA/Megatron-LM, megatron/core/inference/communication/torch_symm_triton/hybrid_v.py
#   at revision 6b96c506ec558f84c3fd19b8713ebf28afa26467 (plus the uncommitted nvl_hybrid changes of the mlsys-disagg branch).
# Modifications: import paths only (megatron.core.* -> package-relative).
# Original header follows.
#
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Hybrid variable-count dispatch / combine: multicast or unicast, chosen on device each step.

The AGV-V / RSV-V kernels (variable_collectives.py) and the A2A-V kernels (all_to_all_v.py)
share the row layout (row rank_token_offset + t of the [global_max, *] symmetric buffers), the
per-step metadata, the early exit on ep_max_tokens, the grid and the barriers. They differ only
in how a row moves:
  * dispatch: one multimem.st of the hidden row to every rank (AGV-V), or one store to each of
    the token's distinct destination ranks (A2A-V);
  * combine: one multimem.ld_reduce over every rank's partial row (RSV-V), or a pull of the
    partial rows of the token's destination ranks, summed in fp32 (A2A-V).
Multicast wins at small global token counts (one operation per row instead of one per
destination: latency); unicast wins at large ones (it moves each row only to the ranks that
need it: bandwidth).

These kernels are the A2A-V kernels with that choice as a branch on a mode flag, read from
step_metadata[3]. The metadata kernel (fused_metadata_update with a threshold) sets the flag once
per step from the EP-wide token count, so the choice needs no host sync and no recapture, and
every layer of a step uses the same mode. Routing ids and probs (or the packed TRT-LLM routing)
are multicast in both modes.

Switching is safe on any step:
  * The expert reads only rows routed to one of its local experts, which arrive in both modes.
  * The ld_reduce combine sums every rank's partial row, so ranks without an expert for a token
    must hold a zero row there: the expert backends that run under 'nvls' already write every
    valid row (zero for tokens with no local expert). The pull combine ignores those rows.
  * Grid, early exit and barrier calls do not depend on the mode, so barriers pair up as in
    either stand-alone kernel.

Numerics: pull sums bf16 partials in fp32 in a fixed order (deterministic); ld_reduce
(acc::f32, bf16x2) can differ by 1 bf16 ulp from it. The combine output can therefore change by
up to 1 ulp when the token count crosses the threshold.
"""

from unittest.mock import MagicMock

import torch

from ._compat import null_decorator

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()
    HAVE_TRITON = False

try:
    from torch._C._distributed_c10d import _SymmetricMemory
except ImportError:
    _SymmetricMemory = MagicMock()

from .all_to_all_v import (
    _MAX_BLOCK_SIZE,
    _MAX_WORLD_SIZE,
    _WARP_SIZE,
    _bf16_hi_to_f32,
    _bf16_lo_to_f32,
    _f32_to_bf16x2,
    _ld_128_or_zero,
    _multicast_row,
    _next_destination,
    _row_params,
)
from .barrier import barrier_ptrs, symm_mem_sync_end, symm_mem_sync_start
from .kernel_config import SYMM_MEM_KERNEL_CONFIG
from .multimem_asm import ld_128, st_128
from .utils import is_device_nvls_capable, sync_threads


@triton.jit
def _hybrid_dispatch_v_kernel(
    hidden_ptr,
    hidden_mc_ptr,
    hidden_peer_ptrs,
    hidden_byte_offset,
    routing_ptr,
    routing_mc_ptr,
    routing_byte_offset,
    probs_ptr,
    probs_mc_ptr,
    probs_byte_offset,
    barrier_mc_ptr,
    barrier_local_ptr,
    local_tokens,
    rank_token_offset_ptr,
    ep_max_tokens_ptr,
    multicast_ptr,
    HIDDEN_PACKS: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_LOCAL_EXPERTS: tl.constexpr,
    ROUTING_PACKS: tl.constexpr,
    ROUTING_BITS: tl.constexpr,
    PROBS_PACKS: tl.constexpr,
    PROBS_BITS: tl.constexpr,
    PACKED: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
):
    """Hybrid dispatch: _a2a_dispatch_v_kernel with a multicast branch on the hidden store.

    Args (beyond _a2a_dispatch_v_kernel's):
        hidden_mc_ptr: multicast pointer of the hidden receive buffer.
        multicast_ptr: device int32 flag (step_metadata[3]); nonzero multicasts the hidden rows.
    """
    pid = tl.program_id(axis=0)

    ep_max_tokens = tl.load(ep_max_tokens_ptr)
    if pid >= ep_max_tokens:
        return
    # Same value on every rank and in every CTA: the branch below never diverges.
    use_multicast = tl.load(multicast_ptr) != 0

    # Triton-3.6 fix (as in variable_collectives.py): widen raw pointer ints to i64.
    hidden_ptr = hidden_ptr.to(tl.int64)
    hidden_mc_ptr = hidden_mc_ptr.to(tl.int64)
    hidden_peer_ptrs = hidden_peer_ptrs.to(tl.int64)
    routing_ptr = routing_ptr.to(tl.int64)
    routing_mc_ptr = routing_mc_ptr.to(tl.int64)
    probs_ptr = probs_ptr.to(tl.int64)
    probs_mc_ptr = probs_mc_ptr.to(tl.int64)

    hidden_u64 = hidden_ptr.to(tl.pointer_type(tl.uint64))
    hidden_mc_u64 = hidden_mc_ptr.to(tl.pointer_type(tl.uint64))
    peer_table = hidden_peer_ptrs.to(tl.pointer_type(tl.uint64))
    if PACKED:
        routing_ids = routing_ptr.to(tl.pointer_type(tl.int32))
    else:
        routing_ids = routing_ptr.to(tl.pointer_type(tl.int64))

    tid = tl.arange(0, BLOCK_SIZE)
    rank_token_offset = tl.load(rank_token_offset_ptr)

    for token_offset in range(pid, local_tokens, tl.num_programs(axis=0)):
        global_row = (rank_token_offset + token_offset).to(tl.int64)

        for channel_offset in range(0, HIDDEN_PACKS, BLOCK_SIZE):
            cols = channel_offset + tid
            mask = cols < HIDDEN_PACKS
            (x, y, z, w) = ld_128(
                hidden_u64 + (token_offset * HIDDEN_PACKS + cols) * 2, mask=mask, multicast_op=False
            )
            if use_multicast:
                # AGV-V: one multicast store reaches every rank.
                st_128(
                    hidden_mc_u64 + hidden_byte_offset // 8 + (global_row * HIDDEN_PACKS + cols) * 2,
                    x, y, z, w,
                    mask=mask,
                    multicast_op=True,
                )
            else:
                # A2A-V: one store to each distinct destination rank.
                sent = tl.full((), 0, tl.int64)
                for k in tl.static_range(TOPK):
                    dst, first, sent = _next_destination(
                        routing_ids, token_offset, sent, k, TOPK, NUM_LOCAL_EXPERTS, PACKED
                    )
                    peer = tl.load(peer_table + dst).to(tl.pointer_type(tl.uint64))
                    st_128(
                        peer + hidden_byte_offset // 8 + (global_row * HIDDEN_PACKS + cols) * 2,
                        x, y, z, w,
                        mask=mask & first,
                        multicast_op=False,
                    )

        # Routing ids and probs: multicast in both modes.
        _multicast_row(
            routing_ptr, routing_mc_ptr, routing_byte_offset, token_offset, global_row, tid,
            ROUTING_PACKS, ROUTING_BITS, BLOCK_SIZE,
        )
        if not PACKED:
            _multicast_row(
                probs_ptr, probs_mc_ptr, probs_byte_offset, token_offset, global_row, tid,
                PROBS_PACKS, PROBS_BITS, BLOCK_SIZE,
            )

    # The release in the barrier covers this CTA's multicast and unicast stores.
    sync_threads()
    symm_mem_sync_end(
        barrier_mc_ptr, barrier_local_ptr, tl.minimum(tl.num_programs(axis=0), ep_max_tokens), RANK, WORLD_SIZE)


@triton.jit
def _hybrid_combine_v_kernel(
    output_ptr,
    partial_mc_ptr,
    partial_peer_ptrs,
    partial_byte_offset,
    routing_ptr,
    barrier_mc_ptr,
    barrier_local_ptr,
    local_tokens,
    rank_token_offset_ptr,
    ep_max_tokens_ptr,
    multicast_ptr,
    HIDDEN_PACKS: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_LOCAL_EXPERTS: tl.constexpr,
    PACKED: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
):
    """Hybrid combine: _a2a_combine_v_kernel with an RSV-V (multimem.ld_reduce) branch.

    Args (beyond _a2a_combine_v_kernel's):
        partial_mc_ptr: multicast pointer of the bf16 partial-output buffer.
        multicast_ptr: device int32 flag (step_metadata[3]); nonzero reduces in the switch.
    """
    pid = tl.program_id(axis=0)

    ep_max_tokens = tl.load(ep_max_tokens_ptr)
    if pid >= ep_max_tokens:
        return
    use_multicast = tl.load(multicast_ptr) != 0

    symm_mem_sync_start(
        barrier_mc_ptr, barrier_local_ptr, tl.minimum(tl.num_programs(axis=0), ep_max_tokens), RANK, WORLD_SIZE)
    sync_threads()

    # Triton-3.6 fix (as in variable_collectives.py): widen raw pointer ints to i64.
    output_ptr = output_ptr.to(tl.int64)
    partial_mc_ptr = partial_mc_ptr.to(tl.int64)
    partial_peer_ptrs = partial_peer_ptrs.to(tl.int64)
    routing_ptr = routing_ptr.to(tl.int64)

    output_u64 = output_ptr.to(tl.pointer_type(tl.uint64))
    partial_mc_u64 = partial_mc_ptr.to(tl.pointer_type(tl.uint64))
    peer_table = partial_peer_ptrs.to(tl.pointer_type(tl.uint64))
    if PACKED:
        routing_ids = routing_ptr.to(tl.pointer_type(tl.int32))
    else:
        routing_ids = routing_ptr.to(tl.pointer_type(tl.int64))

    tid = tl.arange(0, BLOCK_SIZE)
    rank_token_offset = tl.load(rank_token_offset_ptr)

    for token_offset in range(pid, local_tokens, tl.num_programs(axis=0)):
        global_row = (rank_token_offset + token_offset).to(tl.int64)

        if use_multicast:
            # RSV-V: the switch sums the row over every rank (bf16x2, fp32 accumulation).
            for channel_offset in range(0, HIDDEN_PACKS, BLOCK_SIZE):
                cols = channel_offset + tid
                mask = cols < HIDDEN_PACKS
                (x, y, z, w) = ld_128(
                    partial_mc_u64 + partial_byte_offset // 8 + (global_row * HIDDEN_PACKS + cols) * 2,
                    mask=mask,
                    multicast_op=True,
                )
                st_128(
                    output_u64 + (token_offset * HIDDEN_PACKS + cols) * 2,
                    x, y, z, w,
                    mask=mask,
                    multicast_op=False,
                )
        else:
            # A2A-V pull, verbatim. Keep each peer-load address written out in full: computing
            # the row offset once and adding it to each peer base makes the compiler interleave
            # the base-address loads with the row loads (~10% slower pulls).
            for channel_offset in range(0, HIDDEN_PACKS, BLOCK_SIZE):
                cols = channel_offset + tid
                mask = cols < HIDDEN_PACKS
                acc_xl = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
                acc_xh = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
                acc_yl = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
                acc_yh = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
                acc_zl = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
                acc_zh = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
                acc_wl = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
                acc_wh = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
                sent = tl.full((), 0, tl.int64)
                for k in tl.static_range(TOPK):
                    dst, first, sent = _next_destination(
                        routing_ids, token_offset, sent, k, TOPK, NUM_LOCAL_EXPERTS, PACKED
                    )
                    peer = tl.load(peer_table + dst).to(tl.pointer_type(tl.uint64))
                    (x, y, z, w) = _ld_128_or_zero(
                        peer + partial_byte_offset // 8 + (global_row * HIDDEN_PACKS + cols) * 2,
                        mask & first,
                    )
                    acc_xl += _bf16_lo_to_f32(x)
                    acc_xh += _bf16_hi_to_f32(x)
                    acc_yl += _bf16_lo_to_f32(y)
                    acc_yh += _bf16_hi_to_f32(y)
                    acc_zl += _bf16_lo_to_f32(z)
                    acc_zh += _bf16_hi_to_f32(z)
                    acc_wl += _bf16_lo_to_f32(w)
                    acc_wh += _bf16_hi_to_f32(w)

                st_128(
                    output_u64 + (token_offset * HIDDEN_PACKS + cols) * 2,
                    _f32_to_bf16x2(acc_xl, acc_xh),
                    _f32_to_bf16x2(acc_yl, acc_yh),
                    _f32_to_bf16x2(acc_zl, acc_zh),
                    _f32_to_bf16x2(acc_wl, acc_wh),
                    mask=mask,
                    multicast_op=False,
                )
    # No trailing barrier: the next dispatch's barrier protects the partial buffer, as in A2A-V.


def _check_flag(multicast: torch.Tensor):
    assert (
        multicast.numel() == 1 and multicast.dtype == torch.int32 and multicast.is_cuda
    ), "multicast must be a scalar int32 CUDA tensor (step_metadata[3])."


def hybrid_dispatch_v(
    output_hidden: torch.Tensor,
    output_routing: torch.Tensor,
    output_probs,
    input_hidden: torch.Tensor,
    input_routing: torch.Tensor,
    input_probs,
    symm_mem_hdl_hidden: _SymmetricMemory,
    symm_mem_hdl_routing: _SymmetricMemory,
    symm_mem_hdl_probs,
    rank_token_offset: torch.Tensor,
    ep_max_tokens: torch.Tensor,
    multicast: torch.Tensor,
    per_rank_max_tokens: int,
    num_local_experts: int,
    hidden_byte_offset: int = 0,
    routing_byte_offset: int = 0,
    probs_byte_offset: int = 0,
    **kwargs,
):
    """Hybrid dispatch: as a2a_dispatch_v, but the hidden rows are multicast to every rank when
    the device flag `multicast` is nonzero. Packed TRT-LLM routing: pass input_probs,
    output_probs and symm_mem_hdl_probs as None.

    Args (beyond a2a_dispatch_v's):
        multicast: scalar int32 CUDA tensor, the step's mode flag (step_metadata[3]).
    """
    assert HAVE_TRITON, "Triton is required for hybrid_dispatch_v."
    _check_flag(multicast)
    packed = input_probs is None
    if packed:
        # The probs arguments of the kernel are unused; alias the routing ones.
        output_probs, input_probs, symm_mem_hdl_probs = (
            output_routing,
            input_routing,
            symm_mem_hdl_routing,
        )
    for name, inp, out in (
        ("hidden", input_hidden, output_hidden),
        ("routing", input_routing, output_routing),
        ("probs", input_probs, output_probs),
    ):
        assert inp.ndim == 2 and out.ndim == 2, f"{name}: tensors must be 2-D"
        assert inp.shape[1] == out.shape[1], f"{name}: row width mismatch"
        assert inp.is_contiguous(), f"{name}: input must be contiguous"
    local_tokens = input_hidden.shape[0]
    assert input_routing.shape[0] == local_tokens and input_probs.shape[0] == local_tokens
    assert input_routing.dtype == (
        torch.int32 if packed else torch.int64
    ), "routing must be int64 ids, or packed int32 without probs"
    assert input_routing.shape == input_probs.shape, "routing and probs must both be [n, topk]"
    assert is_device_nvls_capable(input_hidden.device), "needs a Hopper+ GPU with NVLink"
    hdls = (symm_mem_hdl_hidden, symm_mem_hdl_routing, symm_mem_hdl_probs)
    assert len({h.rank for h in hdls}) == 1 and len({h.world_size for h in hdls}) == 1
    world_size = symm_mem_hdl_hidden.world_size
    assert world_size <= _MAX_WORLD_SIZE, f"world size {world_size} > {_MAX_WORLD_SIZE}"

    hidden_bits, hidden_packs = _row_params(input_hidden)
    assert hidden_bits == 128, "hidden rows must be 16-byte aligned"
    routing_bits, routing_packs = _row_params(input_routing)
    probs_bits, probs_packs = _row_params(input_probs)

    max_num_blocks = kwargs.get("max_num_blocks", SYMM_MEM_KERNEL_CONFIG.max_num_blocks)
    block_size = min(
        max(triton.next_power_of_2(p) for p in (hidden_packs, routing_packs, probs_packs)),
        _MAX_BLOCK_SIZE,
    )
    num_warps = max(1, block_size // _WARP_SIZE)
    num_blocks = min(per_rank_max_tokens, max_num_blocks)
    SYMM_MEM_KERNEL_CONFIG.check_num_blocks(num_blocks)

    _hybrid_dispatch_v_kernel[(num_blocks, 1, 1)](
        input_hidden.data_ptr(),
        symm_mem_hdl_hidden.multicast_ptr,
        symm_mem_hdl_hidden.buffer_ptrs_dev,
        hidden_byte_offset,
        input_routing.data_ptr(),
        symm_mem_hdl_routing.multicast_ptr,
        routing_byte_offset,
        input_probs.data_ptr(),
        symm_mem_hdl_probs.multicast_ptr,
        probs_byte_offset,
        *barrier_ptrs(symm_mem_hdl_hidden),
        local_tokens=local_tokens,
        rank_token_offset_ptr=rank_token_offset,
        ep_max_tokens_ptr=ep_max_tokens,
        multicast_ptr=multicast,
        HIDDEN_PACKS=hidden_packs,
        TOPK=input_routing.shape[1],
        NUM_LOCAL_EXPERTS=num_local_experts,
        ROUTING_PACKS=routing_packs,
        ROUTING_BITS=routing_bits,
        PROBS_PACKS=probs_packs,
        PROBS_BITS=probs_bits,
        PACKED=packed,
        BLOCK_SIZE=block_size,
        RANK=symm_mem_hdl_hidden.rank,
        WORLD_SIZE=world_size,
        num_warps=num_warps,
    )
    return output_hidden, output_routing, (None if packed else output_probs)


def hybrid_combine_v(
    output: torch.Tensor,
    partial: torch.Tensor,
    symm_mem_hdl_partial: _SymmetricMemory,
    routing: torch.Tensor,
    rank_token_offset: torch.Tensor,
    ep_max_tokens: torch.Tensor,
    multicast: torch.Tensor,
    per_rank_max_tokens: int,
    num_local_experts: int,
    partial_byte_offset: int = 0,
    **kwargs,
) -> torch.Tensor:
    """Hybrid combine: as a2a_combine_v, but each local token's row is summed over every rank by
    multimem.ld_reduce when the device flag `multicast` is nonzero. Every rank's partial buffer
    must then hold a zero row for each valid token it has no expert for.

    Args (beyond a2a_combine_v's):
        multicast: scalar int32 CUDA tensor, the step's mode flag (step_metadata[3]).
    """
    assert HAVE_TRITON, "Triton is required for hybrid_combine_v."
    _check_flag(multicast)
    assert output.ndim == 2 and partial.ndim == 2 and routing.ndim == 2
    assert output.dtype == partial.dtype == torch.bfloat16, "combine supports bf16 partials only"
    assert output.shape[1] == partial.shape[1], "output / partial hidden mismatch"
    assert output.is_contiguous() and routing.is_contiguous()
    assert routing.dtype in (torch.int64, torch.int32) and routing.shape[0] == output.shape[0]
    assert is_device_nvls_capable(output.device), "needs a Hopper+ GPU with NVLink"
    world_size = symm_mem_hdl_partial.world_size
    assert world_size <= _MAX_WORLD_SIZE, f"world size {world_size} > {_MAX_WORLD_SIZE}"
    bits, hidden_packs = _row_params(output)
    assert bits == 128, "hidden rows must be 16-byte aligned"

    max_num_blocks = kwargs.get("max_num_blocks", SYMM_MEM_KERNEL_CONFIG.max_num_blocks)
    block_size = min(triton.next_power_of_2(hidden_packs), _MAX_BLOCK_SIZE)
    num_warps = max(1, block_size // _WARP_SIZE)
    num_blocks = min(per_rank_max_tokens, max_num_blocks)
    SYMM_MEM_KERNEL_CONFIG.check_num_blocks(num_blocks)

    _hybrid_combine_v_kernel[(num_blocks, 1, 1)](
        output.data_ptr(),
        symm_mem_hdl_partial.multicast_ptr,
        symm_mem_hdl_partial.buffer_ptrs_dev,
        partial_byte_offset,
        routing.data_ptr(),
        *barrier_ptrs(symm_mem_hdl_partial),
        local_tokens=output.shape[0],
        rank_token_offset_ptr=rank_token_offset,
        ep_max_tokens_ptr=ep_max_tokens,
        multicast_ptr=multicast,
        HIDDEN_PACKS=hidden_packs,
        TOPK=routing.shape[1],
        NUM_LOCAL_EXPERTS=num_local_experts,
        PACKED=routing.dtype == torch.int32,
        BLOCK_SIZE=block_size,
        RANK=symm_mem_hdl_partial.rank,
        WORLD_SIZE=world_size,
        num_warps=num_warps,
    )
    return output
