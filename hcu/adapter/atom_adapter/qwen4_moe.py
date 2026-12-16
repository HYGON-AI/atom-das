# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4-35B TP1 decode on raw W8A8 expert weights, including slot 256."""

import torch
import triton
import triton.language as tl
from aiter.ops.quant import per_token_quant_hip


@triton.jit
def _gate_up(x, xs, w, scales, ids, out, BLOCK: tl.constexpr):
    # Each route reads the same quantized token. Gate and up occupy
    # contiguous halves of the selected expert, each with its own scale.
    route = tl.program_id(1)
    expert = tl.load(ids + route)
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    k = tl.arange(0, 2048)
    token = route // 9
    act = tl.load(x + token * 2048 + k).to(tl.int32)
    scale = tl.load(xs + token)
    j = expert * 1024 + n
    offset = j[:, None] * 2048 + k[None, :]
    g = tl.load(w + offset).to(tl.int32)
    u = tl.load(w + offset + 512 * 2048).to(tl.int32)
    gate = tl.sum(g * act[None, :], 1).to(tl.float32) * scale * tl.load(scales + j)
    up = tl.sum(u * act[None, :], 1).to(tl.float32) * scale * tl.load(scales + j + 512)
    tl.store(out + route * 512 + n, gate * tl.sigmoid(gate) * up)


@triton.jit
def _down_sum(x, xs, w, scales, ids, probs, out, BLOCK: tl.constexpr):
    # One CTA owns its output columns across all nine routes. No atomics,
    # routing sort, cross-CTA waits or temporary [M, 9, 2048] output.
    token = tl.program_id(1)
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    k = tl.arange(0, 512)
    total = tl.full((BLOCK,), 0.0, tl.float32)
    for i in tl.range(9):
        route = token * 9 + i
        j = tl.load(ids + route) * 2048 + n
        act = tl.load(x + route * 512 + k).to(tl.int32)
        weight = tl.load(w + j[:, None] * 512 + k[None, :]).to(tl.int32)
        dot = tl.sum(weight * act[None, :], 1).to(tl.float32)
        total += (
            dot * tl.load(xs + route) * tl.load(scales + j) * tl.load(probs + route)
        )
    tl.store(out + token * 2048 + n, total)


def decode_experts(x, experts, weights, ids, quantized=None):
    """Inputs are the TP1 router's dense [M,9] probabilities and slot indices."""
    tokens = x.shape[0]
    if quantized is None:
        quantized = per_token_quant_hip(x.contiguous(), quant_dtype=torch.int8)
    xq, xs = quantized
    mid = x.new_empty((tokens * 9, 512))
    _gate_up[(512 // 4, tokens * 9)](
        xq, xs, experts.w13_weight, experts.w13_weight_scale, ids, mid, 4, num_warps=4
    )
    mq, ms = per_token_quant_hip(mid, quant_dtype=torch.int8)
    out = x.new_empty((tokens, 2048))
    _down_sum[(2048 // 8, tokens)](
        mq,
        ms,
        experts.w2_weight,
        experts.w2_weight_scale,
        ids,
        weights,
        out,
        8,
        num_warps=4,
    )
    return out
