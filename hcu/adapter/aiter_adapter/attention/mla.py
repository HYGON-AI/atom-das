# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Reduction for the dense split buffers produced by ATOM QSA."""

import triton
import triton.language as tl


def supports_qsa_split_k():
    """The all-decode, one-query-per-row QSA launch ABI is available."""
    return True


@triton.jit
def _mla_decode_fwd_reduce_kernel(
    out,
    partial,
    maxima,
    sums,
    widths,
    lse,
    tokens,
    heads,
    stride_token,
    stride_head,
    query_len,
    batch_stride,
    batch,
    TILE_SIZE: tl.constexpr,
    KV_LORA_RANK: tl.constexpr,
    query_start_len_ptr,
    BLOCK_Q: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    ALL_DECODE: tl.constexpr,
):
    """Combine unnormalized FP32 accumulators using base-2 softmax statistics.

    Grid (tokens, heads). Width denotes the physical selection width used
    to partition the row, including any -1 slots. Empty partitions inside
    that range have zero mass. Tail partitions have never been written.
    """
    tl.static_assert(ALL_DECODE and BLOCK_Q == 1)
    tl.static_assert(query_start_len_ptr is None)
    tl.static_assert(lse is None)
    tl.static_assert(TILE_SIZE > 0 and KV_LORA_RANK > 0)
    tl.static_assert(NUM_SEGMENTS_PER_SEQ > 0)
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    width = tl.load(widths + token)
    span = tl.cdiv(width, NUM_SEGMENTS_PER_SEQ * TILE_SIZE) * TILE_SIZE
    i = tl.arange(0, triton.next_power_of_2(NUM_SEGMENTS_PER_SEQ))
    written = (i < NUM_SEGMENTS_PER_SEQ) & (i * span < width)
    idx = (token * heads + head) * NUM_SEGMENTS_PER_SEQ + i
    mass = tl.load(sums + idx, written, 0.0)
    active = mass > 0
    peak = tl.load(maxima + idx, active, -float("inf"))
    best = tl.max(peak, 0)
    # Avoid -inf - -inf on an entirely masked row.
    scale = tl.exp2(peak - tl.where(best == -float("inf"), 0.0, best))
    denom = tl.sum(mass * scale, 0)
    d = tl.arange(0, triton.next_power_of_2(KV_LORA_RANK))
    acc = tl.load(
        partial + idx[:, None] * KV_LORA_RANK + d[None, :],
        active[:, None] & (d[None, :] < KV_LORA_RANK),
        0.0,
    )
    result = tl.sum(acc * scale[:, None], 0) / tl.where(denom > 0, denom, 1.0)
    tl.store(
        out + token * stride_token + head * stride_head + d, result, d < KV_LORA_RANK
    )
