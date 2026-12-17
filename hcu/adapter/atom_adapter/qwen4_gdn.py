# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Dispatch ATOM's two WY algorithms by request, in the original packed order."""

import torch
from atom.model_ops.fla_ops import chunk, chunk_scaled_dot_kkt, cumsum, wy_fast
from atom.model_ops.fla_ops.fused_cumsum_kkt import _fused_cumsum_kkt_kernel
from atom.model_ops.fla_ops.fused_merge_recompute import _fused_merge_recompute_kernel
from atom.model_ops.fla_ops.solve_tril import (
    FLA_TRIL_PRECISION,
    merge_16x16_to_64x64_inverse_kernel,
)

from .qwen4_launch import _cache


def _indices(sizes, cu):
    # Keep the original sequence IDs. Each grid entry is (sequence, chunk
    # within that sequence), including the 16-row diagonal solve grid.
    cache = _cache.get()
    key = ("gdn_indices", sizes, cu.device, cu.dtype)
    if cache is not None and key in cache:
        return cache[key]

    def large(tile):
        return [
            (i, j)
            for i, n in enumerate(sizes)
            if n >= 64
            for j in range((n + tile - 1) // tile)
        ]

    small = [(i, 0) for i, n in enumerate(sizes) if n < 64]
    big, diag = large(64), large(16)
    indices = cu.new_tensor(small + big + diag)
    result = indices.split((len(small), len(big), len(diag)))
    if cache is not None:
        cache[key] = result
    return result


def _wy(k, v, g, beta, sizes, cu):
    short, long, diag = _indices(sizes, cu)
    _, t, h, d = v.shape
    hg = k.shape[2]
    gs = torch.empty_like(g, dtype=torch.float32)
    a = k.new_empty((1, t, h, 64), dtype=torch.float32)
    w = torch.empty_like(v)
    u = torch.empty_like(v)

    # The short path scales K before the dot product and rounds the
    # inverse to BF16. The long path applies beta after the dot product.
    # Share storage but never change the reduction for either group.
    grid = (len(short), h)
    cumsum.chunk_local_cumsum_scalar_kernel[grid](
        g, gs, cu, short, T=t, B=1, H=h, BT=64, HEAD_FIRST=False, REVERSE=False
    )
    chunk_scaled_dot_kkt.chunk_scaled_dot_kkt_fwd_kernel[grid](
        k=k, g=gs, beta=beta, A=a, cu_seqlens=cu, chunk_indices=short,
        T=t, H=h, Hg=hg, K=d, BT=64,
    )
    ai = torch.zeros_like(a, dtype=k.dtype)
    merge_16x16_to_64x64_inverse_kernel[grid](
        A=a, Ai=ai, cu_seqlens=cu, chunk_indices=short, T=t, H=h, BT=64,
        USE_TMA=False, DOT_PRECISION=FLA_TRIL_PRECISION,
    )
    wy_fast.recompute_w_u_fwd_kernel[grid](
        k=k, v=v, beta=beta, w=w, u=u, A=ai, g=gs, cu_seqlens=cu,
        chunk_indices=short, T=t, H=h, Hg=hg, K=d, V=d, BT=64, BK=64, BV=64,
    )
    if len(long):
        grid = (len(long), h)
        _fused_cumsum_kkt_kernel[grid](g, k, beta, gs, a, cu, long, t, h, hg, d, 64)
        ai16 = k.new_empty((1, t, h, 16), dtype=torch.float32)
        chunk.solve_tril_16x16_kernel[len(diag), h](
            A=a, Ai=ai16, cu_seqlens=cu, chunk_indices=diag, T=t, H=h, BT=64,
            USE_TMA=False, DOT_PRECISION="ieee",
        )
        _fused_merge_recompute_kernel[grid](
            k, v, beta, gs, a, ai16, w, u, cu, long, t, h, hg, d, d, 64
        )
    return gs, w, u


def packed(q, k, v, g, beta, sizes, opts):
    cu = opts["cu_seqlens"].contiguous()
    q, k, v, g, beta = [x.contiguous() for x in (q, k, v, g, beta)]
    if opts.get("use_qk_l2norm_in_kernel"):
        q = chunk.l2norm_fwd(q)
        k = chunk.l2norm_fwd(k)
    gs, w, u = _wy(k, v, g, beta, sizes, cu)
    initial = opts.get("initial_state")
    history, v_new, state = chunk.chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=gs,
        initial_state=initial.contiguous() if initial is not None else None,
        output_final_state=opts.get("output_final_state", False),
        cu_seqlens=cu,
        state_snapshots=opts.get("state_snapshots"),
    )
    scale = opts.get("scale")
    out = chunk.chunk_fwd_o(
        q=q, k=k, v=v_new, h=history, g=gs,
        scale=k.shape[-1] ** -0.5 if scale is None else scale,
        cu_seqlens=cu, o=opts.get("o"),
    )
    chunk.publish_intermediate_states(
        history if opts.get("keep_intermediate_states") else None
    )
    return out, state
