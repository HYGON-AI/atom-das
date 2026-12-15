# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Experimental launch-minimal TP1 router for finite BF16 inputs."""

import flydsl.compiler as fc
import flydsl.expr as fx
import torch

from .qwen4_flydsl import launch


@fc.kernel
def _route(
    x: fx.Pointer,
    w: fx.Pointer,
    xq: fx.Pointer,
    xs: fx.Pointer,
    ids: fx.Pointer,
    weights: fx.Pointer,
):
    # All 16 waves own the same token. This trades occupancy for eliminating
    # the global logits buffer and the separate top-k launch.
    token = fx.block_idx.x
    lane = fx.thread_idx.x % 64
    wave = fx.thread_idx.x // 64
    scores = fx.SharedAllocator().allocate(fx.Array[fx.Float32, 256]).peek()
    start = token * 2048 + lane * 8
    vals = []
    for k in fx.range_constexpr(4):
        vals.append((x + start + k * 512).load(fx.BFloat16x8).to(fx.Float32))
    if wave == 0:
        peak = fx.Float32(1.0e-10)
        for k in fx.range_constexpr(4):
            peak = fx.max(peak, fx.math.absf(vals[k]).reduce("max"))
        for s in fx.range_constexpr(6):
            peak = fx.max(peak, peak.shuffle_xor(1 << s, 64))
        inv = 127.0 / peak
        for k in fx.range_constexpr(4):
            (xq + start + k * 512).store(fx.math.roundeven(vals[k] * inv).to(fx.Int8))
        if lane == 0:
            xs[token] = peak * (1.0 / 127.0)
            ids[token * 9 + 8] = fx.Int32(256)
    for i in fx.range(17):
        col = i * 16 + wave
        if col < 257:
            acc = fx.Float32(0.0)
            for k in fx.range_constexpr(4):
                vec = (
                    (w + col * 2048 + lane * 8 + k * 512)
                    .load(fx.BFloat16x8)
                    .to(fx.Float32)
                )
                acc = acc + (vals[k] * vec).reduce("add")
            for j in fx.range_constexpr(6):
                acc = acc + acc.shuffle_xor(1 << j, 64)
            if lane == 0:
                score = fx.Float32(fx.BFloat16(acc))
                if col < 256:
                    scores[col] = score
                else:
                    weights[token * 9 + 8] = 1.0 / (1.0 + fx.math.exp(-score))
    fx.gpu.barrier()
    if wave == 0:
        keys = []
        for j in fx.range_constexpr(4):
            idx = lane + j * 64
            score = scores[idx]
            # Order BF16 logits as signed integers. The low 16 bits are
            # available for the tie break, preferring smaller expert ids.
            bits = (score == 0.0).select(fx.Int32(0), score.bitcast(fx.Int32))
            ordered = (bits < 0).select(bits ^ 2147483647, bits)
            keys.append((ordered & -65536) + (255 - idx))
        output = fx.Float32(0.0)
        total = fx.Float32(0.0)
        high = fx.Float32(0.0)
        for s in fx.range_constexpr(8):
            best = fx.max(fx.max(keys[0], keys[1]), fx.max(keys[2], keys[3]))
            for j in fx.range_constexpr(6):
                best = fx.max(best, best.shuffle_xor(1 << j, 64))
            idx = 255 - (best & 255)
            if lane == s:
                ids[token * 9 + s] = idx
            top = scores[idx]
            if fx.const_expr(s == 0):
                high = top
            e = fx.math.exp(top - high)
            total = total + e
            output = (lane == s).select(e, output)
            for j in fx.range_constexpr(4):
                keys[j] = (keys[j] == best).select(fx.Int32(-2147483647), keys[j])
        if lane < 8:
            weights[token * 9 + lane] = output / total


@fc.jit
def _route_launch(
    x: fx.Pointer,
    w: fx.Pointer,
    xq: fx.Pointer,
    xs: fx.Pointer,
    ids: fx.Pointer,
    weights: fx.Pointer,
    m: fx.Constexpr,
    stream: fx.Stream = fx.Stream(None),  # noqa: B008 - FlyDSL stream placeholder
):
    _route(x, w, xq, xs, ids, weights).launch(
        grid=(m, 1, 1), block=(1024, 1, 1), stream=stream
    )


def route(x, w, ids, weights):
    xq = torch.empty_like(x, dtype=torch.int8)
    xs = x.new_empty((x.size(0), 1), dtype=torch.float32)
    launch(_route_launch, (x, w, xq, xs, ids, weights), (x.size(0),))
    return xq, xs
