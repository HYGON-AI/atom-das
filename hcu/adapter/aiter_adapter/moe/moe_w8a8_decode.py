# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Small-batch SiLU MoE on raw INT8 experts with per-output-channel scales."""

import torch
import triton
import triton.language as tl


@triton.jit
def _project(X, S, W, WS, row, cols, K: tl.constexpr):
    k = tl.arange(0, K)
    x = tl.load(X + row * K + k)
    w = tl.load(W + cols[:, None] * K + k[None, :])
    acc = tl.sum(w.to(tl.int32) * x[None, :].to(tl.int32), axis=1)
    return acc.to(tl.float32) * tl.load(S + row) * tl.load(WS + cols)


@triton.jit
def _silu_up(
    X,
    S,
    W,
    WS,
    Ids,
    Mid,
    E,
    H: tl.constexpr,
    I: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
):
    route = tl.program_id(1)
    idx = tl.load(Ids + route)
    valid = (idx >= 0) & (idx < E)
    n = tl.program_id(0) * N + tl.arange(0, N)
    cols = tl.where(valid, idx, 0).to(tl.int64) * (2 * I) + n
    gate = _project(X, S, W, WS, route // R, cols, H)
    up = _project(X, S, W, WS, route // R, cols + I, H)
    tl.store(Mid + route * I + n, tl.where(valid, gate * tl.sigmoid(gate) * up, 0.0))


@triton.jit
def _combine(
    X,
    S,
    W,
    WS,
    Ids,
    Prob,
    Out,
    E,
    H: tl.constexpr,
    I: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
):
    token = tl.program_id(1)
    n = tl.program_id(0) * N + tl.arange(0, N)
    total = tl.full((N,), 0.0, tl.float32)
    for r in tl.range(R):
        route = token * R + r
        idx = tl.load(Ids + route)
        valid = (idx >= 0) & (idx < E)
        cols = tl.where(valid, idx, 0).to(tl.int64) * H + n
        down = _project(X, S, W, WS, route, cols, I)
        # Mask the weight before accumulation to keep a fused multiply-add.
        total += down * tl.where(valid, tl.load(Prob + route), 0.0)
    tl.store(Out + token * H + n, total)


def moe_w8a8_decode(xq, scale, w13, s13, w2, s2, ids, probabilities):
    """Decode 1–4 rows. Raw weights are [E, 2I, H] and [E, H, I].

    Gate precedes up. Scales are FP32 with a trailing singleton dimension.
    Invalid route ids contribute zero. Each row may include shared experts.
    """
    from aiter.ops.quant import per_token_quant_hip

    m, h = xq.shape
    e, _, i = w2.shape
    routes = ids.size(1)
    if not (1 <= m <= 4 and 1 <= routes <= 16 and e > 0 and (h, i) == (2048, 512)):
        raise ValueError("expected 1-4 tokens, 1-16 routes and H=2048, I=512")
    for tensor, shape, dtype in (
        (xq, (m, h), torch.int8),
        (scale, (m, 1), torch.float32),
        (w13, (e, 2 * i, h), torch.int8),
        (s13, (e, 2 * i, 1), torch.float32),
        (w2, (e, h, i), torch.int8),
        (s2, (e, h, 1), torch.float32),
        (ids, (m, routes), torch.int32),
        (probabilities, (m, routes), torch.float32),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
            or tensor.device != xq.device
            or not tensor.is_cuda
        ):
            raise ValueError(f"expected contiguous {shape} {dtype} on the same GPU")
    with torch.cuda.device(xq.device):
        mid = xq.new_empty((m * routes, i), dtype=torch.bfloat16)
        _silu_up[(i // 4, m * routes)](
            xq, scale, w13, s13, ids, mid, e, h, i, routes, 4
        )
        mq, ms = per_token_quant_hip(mid, quant_dtype=torch.int8)
        out = mid.new_empty((m, h))
        _combine[(h // 8, m)](
            mq, ms, w2, s2, ids, probabilities, out, e, h, i, routes, 8
        )
    return out
