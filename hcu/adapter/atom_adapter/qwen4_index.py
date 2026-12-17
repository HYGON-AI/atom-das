# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""QSA BF16 index updates for interleaved 64-channel rotary embeddings."""

import flydsl.compiler as fc
import flydsl.expr as fx

from .qwen4_flydsl import launch


@fc.kernel
def _index_update(
    src: fx.Pointer,
    weight: fx.Pointer,
    cos: fx.Pointer,
    sin: fx.Pointer,
    positions: fx.Pointer,
    slots: fx.Pointer,
    cache: fx.Pointer,
    rope_cache: fx.Pointer,
    dest: fx.Pointer,
    axis_stride: fx.Constexpr,
    token_stride: fx.Constexpr,
    capacity: fx.Constexpr,
    stride: fx.Constexpr,
    rope_stride: fx.Constexpr,
    query: fx.Constexpr,
):
    lane = fx.thread_idx.x
    row = fx.block_idx.x
    head = fx.block_idx.y
    slot = slots[row]
    valid = (slot >= 0) & (slot < capacity)
    if fx.const_expr(query):
        if (head == 0) & valid:
            # Publish the raw key and all three axes before group pooling.
            for t in fx.range_constexpr(2):
                d = lane + t * 64
                cache[slot * stride + d] = src[row * 640 + 512 + d]
            if lane < 3:
                rope_cache[slot * rope_stride + lane] = positions[
                    row * token_stride + lane * axis_stride
                ]
        start = row * 640 + head * 128
        a = fx.Float32(src[start + lane])
        b = fx.Float32(src[start + lane + 64])
    else:
        # One complete ratio-4 group always belongs to a single physical
        # page. Its first raw slot is four times its compressed slot.
        a = fx.Float32(0.0)
        b = fx.Float32(0.0)
        if valid:
            for t in fx.range_constexpr(4):
                offset = (slot * 4 + t) * token_stride + lane
                a = a + fx.Float32(src[offset])
                b = b + fx.Float32(src[offset + 64])
        a = fx.Float32(fx.BFloat16(a * 0.25))
        b = fx.Float32(fx.BFloat16(b * 0.25))
    ss = a * a + b * b
    for i in fx.range_constexpr(6):
        ss = ss + ss.shuffle_xor(1 << i, 64)
    inv = fx.math.rsqrt(ss / 128.0 + 1.0e-6)
    x = fx.BFloat16(a * inv * (1.0 + fx.Float32(weight[lane])))
    y = fx.BFloat16(b * inv * (1.0 + fx.Float32(weight[lane + 64])))
    # Sections [11,11,10] interleave the 32 frequencies as T,H,W,T,H,...
    freq = lane % 32
    if fx.const_expr(query):
        pos = positions[row * token_stride + (freq % 3) * axis_stride]
    else:
        pos = fx.Int64(0)
        if valid:
            pos = rope_cache[slot * 4 * rope_stride + freq % 3]
    off = pos * 32 + freq
    other = fx.Float32(x).shuffle_xor(32, 64)
    pair = (lane < 32).select(-other, other)
    # Preserve the two BF16 roundings before the final sum.
    xc = fx.BFloat16(fx.Float32(x) * fx.Float32(fx.BFloat16(cos[off])))
    ys = fx.BFloat16(pair * fx.Float32(fx.BFloat16(sin[off])))
    rotated = fx.BFloat16(fx.Float32(xc) + fx.Float32(ys))
    if fx.const_expr(query):
        out = row * 512 + head * 128 + lane
        dest[out] = rotated
        dest[out + 64] = y
    else:
        if valid:
            cache[slot * stride + lane] = rotated
            cache[slot * stride + lane + 64] = y


@fc.jit
def _index_launch(
    src: fx.Pointer,
    weight: fx.Pointer,
    cos: fx.Pointer,
    sin: fx.Pointer,
    positions: fx.Pointer,
    slots: fx.Pointer,
    cache: fx.Pointer,
    rope_cache: fx.Pointer,
    dest: fx.Pointer,
    axis_stride: fx.Constexpr,
    token_stride: fx.Constexpr,
    capacity: fx.Constexpr,
    stride: fx.Constexpr,
    rope_stride: fx.Constexpr,
    query: fx.Constexpr,
    rows: fx.Constexpr,
    stream: fx.Stream = fx.Stream(None),  # noqa: B008 - FlyDSL stream placeholder
):
    _index_update(
        src,
        weight,
        cos,
        sin,
        positions,
        slots,
        cache,
        rope_cache,
        dest,
        axis_stride,
        token_stride,
        capacity,
        stride,
        rope_stride,
        query,
    ).launch(grid=(rows, 4 if query else 1, 1), block=(64, 1, 1), stream=stream)


def update(src, weight, rope, positions, slots, cache, rope_cache):
    query = positions is not None
    rows = slots.numel()
    dest = src.new_empty((rows, 4, 128)) if query else cache
    args = (
        src,
        weight,
        rope.cos_cache,
        rope.sin_cache,
        positions if query else slots,
        slots,
        cache,
        rope_cache,
        dest,
    )
    axis = positions.stride(0) if query else 0
    stride = positions.stride(1) if query else src.stride(1)
    launch(
        _index_launch,
        args,
        (
            axis,
            stride,
            cache.shape[0] * cache.shape[1],
            cache.stride(1),
            rope_cache.stride(1),
            query,
            rows,
        ),
    )
    return dest
