# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""``aiter.ops.triton.unified_attention`` with SHUFFLE KV-cache support.

Why this exists
---------------
ATOM's MHA path under ``ATOM_USE_UNIFIED_ATTN=1`` allocates the KV pool in the
*SHUFFLE* order and passes ``shuffled_kv_cache=True`` to ``unified_attention``.
The ``unified_attention`` aiter-das ships has neither the parameter nor a
shuffle branch: it indexes the cache as a 4-D
``[num_blocks, block_size, num_kv_heads, head_dim]`` tensor with three strides.
Feed it a 5-D SHUFFLE pool and the offsets are wrong at every element.

The two orders, from ``atom/model_ops/attentions/mha_kv_pool.py``::

    K: [num_blocks, num_kv_heads, head_dim // x, block_size, x]
    V: [num_blocks, num_kv_heads, block_size // x, head_dim, x]

with ``x = 16 // itemsize`` (8 for bf16). K keeps a token-major span inside one
(head, head_dim/x) slot; V is already split by the pack along the block axis.
Only the *offsets* differ -- the softmax is untouched -- so this kernel is the
same algorithm with a five-term address instead of a four-term one.

Feature envelope
----------------
Implemented: bf16/fp16 Q and KV cache, GQA (``num_query_heads % num_kv_heads
== 0``), causal, optional left sliding window, optional sinks, both cache
orders. Everything else raises: fp8 KV, ALiBi, softcap, qq_bias, mm_prefix,
token-quantized caches with per-head descales. Those are separate kernels in
aiter and porting them without a test would be worse than refusing.

The eager reference for this kernel is in ``matrix/test_attention_adapter.py``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["unified_attention", "supports"]


@triton.jit
def _seq_index(cu_ptr, token, n_seqs):
    """Binary search: index of the sequence that owns ``token``."""
    lo = 0
    hi = n_seqs - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if tl.load(cu_ptr + mid + 1) <= token:
            lo = mid + 1
        else:
            hi = mid
    return lo


@triton.jit
def _unified_attention_kernel(
    out_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    sink_ptr,
    block_table_ptr,
    seqused_k_ptr,
    cu_seqlens_q_ptr,
    n_seqs,
    softmax_scale,
    MAX_Q_BLOCKS: tl.constexpr,
    num_q_heads: tl.constexpr,
    QPK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TILE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_PADDED: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    X: tl.constexpr,
    SHUFFLE: tl.constexpr,
    USE_SINKS: tl.constexpr,
    SLIDING: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    q_stride_0,
    q_stride_1,
    o_stride_0,
    o_stride_1,
    k_s0,
    k_s1,
    k_s2,
    k_s3,
    k_s4,
    v_s0,
    v_s1,
    v_s2,
    v_s3,
    v_s4,
    bt_stride,
):
    pid = tl.program_id(0)
    kv_head = tl.program_id(1)

    # Grid is (sequence, block inside the sequence): a block of queries must
    # never straddle a sequence boundary, because the KV length and the block
    # table row are per sequence. Sizing the grid by ``max_seqlen_q`` instead of
    # by the token count is what makes that possible.
    seq = pid // MAX_Q_BLOCKS
    q_block = pid % MAX_Q_BLOCKS

    offs_m = tl.arange(0, BLOCK_M * QPK)
    offs_d = tl.arange(0, HEAD_DIM_PADDED)
    offs_t = tl.arange(0, TILE)

    seq_start = tl.load(cu_seqlens_q_ptr + seq)
    seq_stop = tl.load(cu_seqlens_q_ptr + seq + 1)
    if q_block * BLOCK_M >= seq_stop - seq_start:
        return  # this sequence has fewer query tokens than the grid allows for

    token = seq_start + q_block * BLOCK_M + offs_m // QPK
    q_head = kv_head * QPK + offs_m % QPK

    dim_mask = offs_d < HEAD_DIM
    row_mask = token < seq_stop

    # Padding rows in the last block of a sequence would otherwise inflate the
    # tile count below, so their position is clamped to the first token.
    q_pos = tl.where(row_mask, token - seq_start, 0)
    # `seqused_k` is the *total* KV length (cached prefix + this step's tokens),
    # the same contract aiter's kernel uses: it derives the prefix by
    # subtracting the query length. Treating it as the prefix shifts the causal
    # mask by the query length, which reads as fluent-but-wrong text.
    context_len = tl.load(seqused_k_ptr + seq) - (seq_stop - seq_start)

    # Q : (BLOCK_M * QPK, HEAD_DIM_PADDED)
    q = tl.load(
        q_ptr + token[:, None] * q_stride_0 + q_head[:, None] * q_stride_1 + offs_d[None, :],
        mask=row_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )

    if USE_SINKS:
        m_i = tl.load(sink_ptr + q_head, mask=row_mask, other=float("-inf")).to(
            tl.float32
        )
        l_i = tl.full([BLOCK_M * QPK], 1.0, dtype=tl.float32)
    else:
        # Same finite floor as the masked scores: with -inf here the first
        # tile's ``exp2(m_i - m_new)`` is ``exp2(inf)`` and the accumulator
        # turns NaN.
        m_i = tl.full([BLOCK_M * QPK], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M * QPK], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M * QPK, HEAD_DIM_PADDED], dtype=tl.float32)

    # Uniform KV length across the block would over-read padding rows; clamp per
    # token instead: causal reaches context_len + q_pos + 1 keys at most.
    kv_len = context_len + tl.max(q_pos, axis=0) + 1
    num_tiles = tl.cdiv(kv_len, TILE)

    bt_row = block_table_ptr + seq * bt_stride

    for tile in range(0, num_tiles):
        kpos = tile * TILE + offs_t
        kv_mask = kpos < kv_len
        phys = tl.load(bt_row + kpos // BLOCK_SIZE, mask=kv_mask, other=0).to(tl.int64)
        boff = kpos % BLOCK_SIZE

        if SHUFFLE:
            d_hi = offs_d // X
            d_lo = offs_d % X
            k_off = (
                phys[None, :] * k_s0
                + kv_head * k_s1
                + d_hi[:, None] * k_s2
                + boff[None, :] * k_s3
                + d_lo[:, None] * k_s4
            )
            v_off = (
                phys[:, None] * v_s0
                + kv_head * v_s1
                + (boff // X)[:, None] * v_s2
                + offs_d[None, :] * v_s3
                + (boff % X)[:, None] * v_s4
            )
        else:
            k_off = (
                phys[None, :] * k_s0
                + boff[None, :] * k_s1
                + kv_head * k_s2
                + offs_d[:, None] * k_s3
            )
            v_off = (
                phys[:, None] * v_s0
                + boff[:, None] * v_s1
                + kv_head * v_s2
                + offs_d[None, :] * v_s3
            )

        k = tl.load(
            k_ptr + k_off,
            mask=dim_mask[:, None] & kv_mask[None, :],
            other=0.0,
        )
        v = tl.load(
            v_ptr + v_off,
            mask=kv_mask[:, None] & dim_mask[None, :],
            other=0.0,
        )

        qk = tl.dot(q, k) * softmax_scale  # (BLOCK_M*QPK, TILE)

        allowed = kpos[None, :] <= (context_len + q_pos[:, None])
        if SLIDING:
            allowed = allowed & (kpos[None, :] >= (context_len + q_pos[:, None] - WINDOW_LEFT))
        # A finite floor, not -inf: a fully-masked row would make
        # ``-inf - (-inf)`` in the running max below, i.e. NaN, and one NaN
        # row poisons the whole tile.
        qk = tl.where(allowed, qk, -1.0e30)

        row_max = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, row_max)
        alpha = tl.exp2((m_i - m_new) * 1.4426950408889634)
        p = tl.exp2((qk - m_new[:, None]) * 1.4426950408889634)
        p = tl.where(allowed, p, 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    acc = acc / tl.maximum(l_i, 1.0e-30)[:, None]
    tl.store(
        out_ptr + token[:, None] * o_stride_0 + q_head[:, None] * o_stride_1 + offs_d[None, :],
        acc,
        mask=row_mask[:, None] & dim_mask[None, :],
    )


def supports(
    *,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    alibi_slopes=None,
    softcap: float = 0,
    qq_bias=None,
    # attention sinks are supported; mm_prefix is not
    mm_prefix_range=None,
    output_scale=None,
) -> tuple[bool, str]:
    """Whether this kernel covers the request; the second value says why not."""
    if q_dtype not in (torch.bfloat16, torch.float16):
        return False, f"q dtype {q_dtype} (only bf16/fp16)"
    if kv_dtype not in (torch.bfloat16, torch.float16):
        return False, f"kv cache dtype {kv_dtype} (only bf16/fp16; fp8 needs the scaled path)"
    if alibi_slopes is not None:
        return False, "alibi_slopes"
    if softcap:
        return False, "softcap"
    if qq_bias is not None:
        return False, "qq_bias"
    if mm_prefix_range is not None:
        return False, "mm_prefix_range"
    if output_scale is not None:
        return False, "output_scale (quantized output)"
    return True, ""


def unified_attention(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    causal,
    window_size,
    block_table,
    softcap=0,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    seq_threshold_3D=None,
    num_par_softmax_segments=None,
    softmax_segm_output=None,
    softmax_segm_max=None,
    softmax_segm_expsum=None,
    alibi_slopes=None,
    output_scale=None,
    qq_bias=None,
    sinks=None,
    mm_prefix_range=None,
    use_alibi_sqrt=False,
    shuffled_kv_cache: bool = False,
):
    """Drop-in for ``aiter.ops.triton.unified_attention`` with SHUFFLE caches."""
    if not causal:
        raise NotImplementedError(
            "aiter_adapter.unified_attention: non-causal attention is not ported"
        )
    ok, why = supports(
        q_dtype=q.dtype,
        kv_dtype=k.dtype,
        alibi_slopes=alibi_slopes,
        softcap=softcap,
        qq_bias=qq_bias,
        mm_prefix_range=mm_prefix_range,
        output_scale=output_scale,
    )
    if not ok:
        raise NotImplementedError(f"aiter_adapter.unified_attention: unsupported {why}")

    n_seqs = cu_seqlens_q.numel() - 1
    if n_seqs <= 0:
        return out

    # SHUFFLE: [blocks, kv_heads, head_dim/x, block_size, x]
    # flash:   [blocks, block_size, kv_heads, head_dim]
    num_q_heads = q.shape[1]
    if shuffled_kv_cache:
        if k.ndim != 5 or v.ndim != 5:
            raise ValueError("SHUFFLE requires five-dimensional K and V")
        blocks, num_kv_heads, groups, block_size, pack = k.shape
        if (
            pack != 16 // q.element_size()
            or k.dtype != q.dtype
            or v.dtype != q.dtype
            or groups * pack != q.shape[2]
            or block_size % pack
            or v.shape != (blocks, num_kv_heads, block_size // pack, q.shape[2], pack)
        ):
            raise ValueError("incompatible SHUFFLE K/V cache shape or dtype")
        if out.dtype != q.dtype:
            raise NotImplementedError("quantized SHUFFLE output is unsupported")
    else:
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError("FLASH requires four-dimensional K and V")
        num_kv_heads, block_size = k.shape[2], k.shape[1]
    if not num_kv_heads or num_q_heads % num_kv_heads:
        raise NotImplementedError(
            f"aiter_adapter.unified_attention: {num_q_heads} query heads do not "
            f"divide {num_kv_heads} KV heads"
        )
    qpk = num_q_heads // num_kv_heads
    head_dim = q.shape[2]

    if shuffled_kv_cache:
        x = pack
        k_s = k.stride()
        v_s = v.stride()
    else:
        x = 1
        k_s = (*k.stride(), 0)
        v_s = (*v.stride(), 0)

    window_left = -1
    if window_size is not None:
        left, right = (window_size if isinstance(window_size, (tuple, list)) else (window_size, 0))
        if right not in (-1, 0):
            raise NotImplementedError(
                f"aiter_adapter.unified_attention: right window {right} is not ported"
            )
        window_left = left

    BLOCK_M = 16
    TILE = 128

    max_q_blocks = max(1, triton.cdiv(int(max_seqlen_q), BLOCK_M))
    grid = (n_seqs * max_q_blocks, num_kv_heads)
    _unified_attention_kernel[grid](
        out,
        q,
        k,
        v,
        sinks if sinks is not None else q,
        block_table,
        seqused_k,
        cu_seqlens_q,
        n_seqs,
        float(softmax_scale),
        MAX_Q_BLOCKS=max_q_blocks,
        num_q_heads=num_q_heads,
        QPK=qpk,
        BLOCK_M=BLOCK_M,
        TILE=TILE,
        HEAD_DIM=head_dim,
        HEAD_DIM_PADDED=triton.next_power_of_2(head_dim),
        BLOCK_SIZE=block_size,
        X=x,
        SHUFFLE=shuffled_kv_cache,
        USE_SINKS=sinks is not None,
        SLIDING=window_left >= 0,
        WINDOW_LEFT=window_left if window_left >= 0 else 0,
        q_stride_0=q.stride(0),
        q_stride_1=q.stride(1),
        o_stride_0=out.stride(0),
        o_stride_1=out.stride(1),
        k_s0=k_s[0],
        k_s1=k_s[1],
        k_s2=k_s[2],
        k_s3=k_s[3],
        k_s4=k_s[4],
        v_s0=v_s[0],
        v_s1=v_s[1],
        v_s2=v_s[2],
        v_s3=v_s[3],
        v_s4=v_s[4],
        bt_stride=block_table.stride(0),
    )
    return out
