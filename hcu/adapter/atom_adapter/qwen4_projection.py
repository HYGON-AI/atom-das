# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Short BF16 request projections for Qwen4 TP2 on gfx938."""

import torch
import triton
import triton.language as tl


@triton.jit
def _skinny(X, W, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    # Match the HCU BF16 wvSpltK reduction. One wave handles B output
    # channels and reuses the weights across up to four independent rows.
    P: tl.constexpr = triton.next_power_of_2(M)
    rows = tl.program_id(0) * B + tl.arange(0, B)
    tokens = tl.arange(0, P)
    lanes = tl.arange(0, 64)
    acc = tl.full((P, B, 64), 0.0, tl.float32)
    for i in tl.range(0, K // 64, loop_unroll_factor=8):
        col = i * 64 + lanes
        w = tl.load(W + rows[:, None] * K + col[None, :]).to(tl.float32)
        x = tl.load(X + (tokens % M)[:, None] * K + col[None, :]).to(tl.float32)
        acc = tl.fma(w[None, :, :], x[:, None, :], acc)

    # tl.sum can reorder the FP32 adds and change BF16 tie breaking.
    for shift in tl.static_range(5, -1, -1):
        idx = tl.broadcast_to((lanes ^ (1 << shift))[None, None, :], (P, B, 64))
        acc += tl.gather(acc, idx, axis=2)
    ptr = Y + tokens[:, None, None] * N + rows[None, :, None]
    valid = (lanes[None, None, :] == 0) & (tokens[:, None, None] < M)
    tl.store(tl.broadcast_to(ptr, (P, B, 64)), acc, mask=valid)


_SKINNY_SHAPES = {
    (8192, 256),
    (2048, 2048),
    (4608, 2048),
    (6176, 2048),
    (640, 2048),
    (8192, 2048),
    (256, 8192),
    (260, 8192),
}


def project(x, weight, sizes, gemm):
    """Keep each BLAS M and coalesce only independent skinny rows."""
    n, k = weight.shape
    if (
        (n, k) not in _SKINNY_SHAPES
        or not x.is_cuda
        or x.device != weight.device
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.shape[1] != k
        or gemm.save_gemm
        or getattr(gemm, "_bf16", None)
        or torch.is_grad_enabled()
    ):
        if len(sizes) == 1:
            return gemm.mm(x, weight, otype=x.dtype)
        return torch.cat([gemm.mm(a, weight, otype=a.dtype) for a in x.split(sizes)])

    def mm(a):
        m = a.shape[0]
        if m <= 4:
            b = 1 if k == 8192 else 2
            y = a.new_empty(m, n)
            _skinny[(n // b,)](a, weight, y, m, n, k, b, num_warps=1)
            return y
        # The untuned BF16 dispatch is F.linear. Let AITER initialize
        # its tables and retain any user-provided solutions.
        if gemm.extensions_created and not gemm.solids:
            return torch.nn.functional.linear(a, weight)
        return gemm.mm(a, weight, otype=a.dtype)

    if x.shape[0] <= 4:
        return mm(x)
    return torch.cat([mm(a) for a in x.split(sizes)])
