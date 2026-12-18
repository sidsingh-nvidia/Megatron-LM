# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route CUDA-graph padding rows to no expert (-1) before dispatch.

Megatron's NVLS dispatchers do this with mask_routing_padding: local row r is padding iff
r + sp_rank * local_rows >= real_token_count, in the DP rank's pre-sequence-parallel frame. vLLM
pads the token axis at the tail too and marks it in the forward context's ``is_padding``
(``is_padding[num_tokens_unpadded:] = True``, a slice of a persistent buffer, so the mask is
graph-safe); the sequence-parallel chunk of TP rank r is rows [r * chunk, (r + 1) * chunk) of the
DP rank's tokens (padded up to a multiple of the TP size). Row g is padding iff g is past the end
of ``is_padding`` or ``is_padding[g]``. Same frame and boundary as Megatron.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _mask_padding_rows_kernel(
    src_ptr,
    dst_ptr,
    is_padding_ptr,
    num_rows,
    num_padded,
    row_offset,
    TOPK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_TOPK)
    row_ok = rows < num_rows
    g = rows + row_offset
    in_range = g < num_padded
    pad = tl.load(is_padding_ptr + g, mask=row_ok & in_range, other=1).to(tl.int1)
    pad = pad | (g >= num_padded)
    offs = rows[:, None] * TOPK + cols[None, :]
    m = row_ok[:, None] & (cols[None, :] < TOPK)
    vals = tl.load(src_ptr + offs, mask=m, other=0)
    vals = vals.to(dst_ptr.dtype.element_ty)
    vals = tl.where(pad[:, None], tl.full(vals.shape, -1, vals.dtype), vals)
    tl.store(dst_ptr + offs, vals, mask=m)


def mask_padding_rows(
    topk_ids: torch.Tensor,
    is_padding: torch.Tensor,
    row_offset: int,
    out_dtype: torch.dtype = None,
) -> torch.Tensor:
    """A new tensor = ``topk_ids`` with padding rows set to -1, cast to ``out_dtype`` (default: the
    input's) in the same pass (the hybrid dispatch takes int64 ids; vLLM's are int32).

    topk_ids: [N, topk] integer, contiguous. is_padding: bool [P] over the DP rank's padded tokens.
    row_offset: global index of local row 0 (sp_rank * N under sequence parallelism, else 0).
    """
    assert topk_ids.dim() == 2 and topk_ids.is_contiguous()
    assert is_padding.dtype == torch.bool and is_padding.is_contiguous()
    out = torch.empty_like(topk_ids, dtype=out_dtype or topk_ids.dtype)
    rows, topk = topk_ids.shape
    if rows == 0:
        return out
    block_m = 8 if rows < 64 else 128
    _mask_padding_rows_kernel[(triton.cdiv(rows, block_m),)](
        topk_ids,
        out,
        is_padding.view(torch.uint8),
        rows,
        is_padding.numel(),
        row_offset,
        TOPK=topk,
        BLOCK_M=block_m,
        BLOCK_TOPK=triton.next_power_of_2(topk),
    )
    return out
