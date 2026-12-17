# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Row-wise expert selection for finite router logits."""

import torch
import triton
import triton.language as tl
from triton.language.extra.hip import libdevice


@triton.jit
def _route(
    w,
    ids,
    mapping,
    logits,
    bias,
    valid_rows,
    scale,
    sw,
    si,
    sm,
    sx,
    rows,
    experts,
    K: tl.constexpr,
    SHARED: tl.constexpr,
    MODE: tl.constexpr,
    RENORM: tl.constexpr,
    BLOCK: tl.constexpr,
    PICKS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    x = tl.load(logits + row * sx + col, col < experts, -float("inf")).to(tl.float32)
    if MODE == 0:
        scores = libdevice.exp(x - tl.max(x, 0))
        rank = x
    else:
        if MODE == 1:
            scores = tl.sigmoid(x)
        else:
            scores = tl.sqrt(tl.maximum(x, 0.0) + libdevice.log1p(tl.exp(-tl.abs(x))))
        rank = scores
        if bias is not None:
            rank += tl.load(bias + col, col < experts, 0.0).to(tl.float32)
    rank = tl.where(col < experts, rank, -float("inf"))
    slot = tl.arange(0, PICKS)
    chosen = tl.full((PICKS,), -1, tl.int32)
    selected = tl.full((PICKS,), 0.0, tl.float32)
    # Preserve the scalar accumulation order of the ATOM softmax router.
    total = 0.0
    for j in tl.static_range(K):
        winner = tl.argmax(rank, 0, tie_break_left=True)
        hit = col == winner
        chosen = tl.where(slot == j, winner, chosen)
        score = tl.sum(tl.where(hit, scores, 0.0), 0)
        selected = tl.where(slot == j, score, selected)
        if MODE == 0:
            total += score
        rank = tl.where(hit, -float("inf"), rank)
    if MODE == 0:
        if not RENORM:
            total = tl.sum(scores, 0)
        selected *= 1.0 / total
        selected = tl.where(
            selected.to(tl.uint32, bitcast=True) < 0x00800000, 0.0, selected
        )
    elif RENORM:
        denom = tl.sum(selected, 0)
        selected /= tl.where(denom > 0.0, denom, 1.0)
    valid = row < rows
    if valid_rows is not None:
        valid = row < tl.load(valid_rows)
    tl.store(w + row * sw + slot, tl.where(valid, selected * scale, 0.0), slot < K)
    tl.store(ids + row * si + slot, tl.where(valid, chosen, -1), slot < K)
    if mapping is not None:
        tl.store(
            mapping + row * sm + slot, tl.where(valid, slot * rows + row, -1), slot < K
        )
    for j in tl.static_range(SHARED):
        shared = tl.load(logits + row * sx + experts + j).to(tl.float32)
        prob = 1.0 / (1.0 + libdevice.exp(-shared))
        prob = tl.where(prob.to(tl.uint32, bitcast=True) < 0x00800000, 0.0, prob)
        tl.store(w + row * sw + K + j, prob)


def route(
    weights, ids, mapping, logits, valid, renorm, mode, shared=0, bias=None, scale=1.0
):
    if (
        logits.ndim != 2
        or not logits.is_cuda
        or logits.dtype not in (torch.float32, torch.float16, torch.bfloat16)
    ):
        raise ValueError("expected floating HIP router matrix")
    rows, width = logits.shape
    experts = width - shared
    k = ids.size(1)
    if not (1 <= k <= min(32, experts) and experts <= 4096 and 0 <= shared <= 32):
        raise ValueError("invalid routed expert count, k or shared count")
    if weights.size(1) < k + shared:
        raise ValueError("weights must hold both routed and shared columns")
    for buf, dtype in (
        (weights, torch.float32),
        (ids, torch.int32),
        (mapping, torch.int32),
    ):
        if buf is not None and (
            buf.ndim != 2
            or buf.size(0) != rows
            or buf.size(1) < k
            or buf.dtype != dtype
        ):
            raise ValueError("invalid routing output shape or dtype")
    if valid is not None and (
        valid.numel() != 1 or valid.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("num_valid_rows must be a scalar integer tensor")
    if bias is not None and (bias.shape != (experts,) or not bias.is_floating_point()):
        raise ValueError("expected one correction per expert")
    for buf in (logits, weights, ids, mapping, valid, bias):
        if buf is not None and (
            buf.device != logits.device or (buf.ndim and buf.stride(-1) != 1)
        ):
            raise ValueError(
                "routing tensors require a common device and unit inner stride"
            )
    if rows:
        with torch.cuda.device(logits.device):
            _route[(rows,)](
                weights,
                ids,
                mapping,
                logits,
                bias,
                valid,
                scale,
                weights.stride(0),
                ids.stride(0),
                mapping.stride(0) if mapping is not None else 0,
                logits.stride(0),
                rows,
                experts,
                k,
                shared,
                mode,
                renorm,
                triton.next_power_of_2(experts),
                triton.next_power_of_2(k),
                num_warps=1,
                enable_fp_fusion=False,
            )
