# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Single-request FlyDSL kernels for Qwen4 verification on gfx938."""

from functools import cache

import flydsl.compiler as fc
import flydsl.expr as fx
import torch


@cache
def _compiled(fn, device, dtypes, constants):
    # Compilation is per device, signature and shape. Keep tensor addresses
    # and the stream out of the cache to avoid pinning graph buffers.
    ptrs = [fc.from_c_void_p(dtype, None) for dtype in dtypes]
    return fc.compile(
        fn, *ptrs, *constants, torch.cuda.current_stream(device), compile_only=True
    )


def launch(fn, tensors, constants):
    # MTP's first draft step is eager, even under FULL graph replay. Running
    # the JIT frontend on that step can cost more than all device work.
    types = {
        torch.bfloat16: fx.BFloat16,
        torch.float32: fx.Float32,
        torch.int64: fx.Int64,
        torch.int32: fx.Int32,
        torch.int8: fx.Int8,
    }
    device = tensors[0].device
    compiled = _compiled(fn, device, tuple(types[t.dtype] for t in tensors), constants)
    compiled(
        *(t.data_ptr() for t in tensors), *constants, torch.cuda.current_stream(device)
    )


@fc.kernel
def _select_expand(
    logits: fx.Pointer,
    pos: fx.Pointer,
    req: fx.Pointer,
    ctx: fx.Pointer,
    out: fx.Pointer,
    requests: fx.Constexpr,
):
    row = fx.block_idx.x
    tid = fx.thread_idx.x
    buf = fx.SharedAllocator().allocate(fx.Array[fx.Int64, 4096]).peek()
    r = req[row]
    n = ctx[fx.min(fx.max(r, fx.Int32(0)), fx.Int32(requests - 1))]
    p = pos[row]
    valid = (r >= 0) & (r < requests) & (p >= 0) & (p < n)
    length = valid.select(fx.Int32(p) + 1, fx.Int32(0))
    groups = length // 4
    # Scores are nonnegative sums of ReLUs. Pack the column in the low
    # bits so equal scores prefer lower ids even at the top-k boundary.
    for h in fx.range_constexpr(2):
        col = tid + h * 1024
        score = logits[row * 2048 + col]
        bits = (score > 0.0).select(score.bitcast(fx.Int32), fx.Int32(0))
        key = fx.Int64(bits) * 4096 + fx.Int64(2048 - col)
        buf[col] = (col < groups).select(key, fx.Int64(0))
    fx.gpu.barrier()
    # Bitonic network. Each thread owns one pair, alternating two LDS
    # banks so one barrier suffices for every stage. 66 stages end in bank 0.
    bank = fx.Int32(0)
    for i in fx.range(11):
        for j in fx.range(i + 1):
            stride = fx.Int32(1) << (i - j)
            lo = tid * 2 - (tid & (stride - 1))
            hi = lo + stride
            a = buf[bank + lo]
            b = buf[bank + hi]
            keep = (a >= b) == ((lo & (fx.Int32(2) << i)) == 0)
            bank = 2048 - bank
            buf[bank + lo] = keep.select(a, b)
            buf[bank + hi] = keep.select(b, a)
            fx.gpu.barrier()
    end = fx.min(groups, fx.Int32(512)) * 4
    for h in fx.range_constexpr(3):
        col = tid + h * 1024
        if col < 2051:
            group = 2048 - fx.Int32(buf[col // 4] & 4095)
            tail = groups * 4 + col - end
            last = (tail < length).select(tail, fx.Int32(-1))
            out[row * 2051 + col] = (col < end).select(group * 4 + col % 4, last)


@fc.jit
def _select_launch(
    logits: fx.Pointer,
    pos: fx.Pointer,
    req: fx.Pointer,
    ctx: fx.Pointer,
    out: fx.Pointer,
    requests: fx.Constexpr,
    rows: fx.Constexpr,
    stream: fx.Stream = fx.Stream(None),  # noqa: B008 - FlyDSL stream placeholder
):
    _select_expand(logits, pos, req, ctx, out, requests).launch(
        grid=(rows, 1, 1), block=(1024, 1, 1), stream=stream
    )


def select_expand(logits, pos, req, ctx):
    rows = logits.shape[0]
    out = torch.empty((rows, 2051), dtype=torch.int32, device=logits.device)
    launch(_select_launch, (logits, pos, req, ctx, out), (ctx.numel(), rows))
    return out


@fc.kernel
def _project(
    x: fx.Pointer,
    w: fx.Pointer,
    out: fx.Pointer,
    xq: fx.Pointer,
    xs: fx.Pointer,
    ids: fx.Pointer,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    quant: fx.Constexpr,
):
    lane = fx.thread_idx.x
    col = fx.block_idx.x
    if col < n:
        acc = [fx.Float32(0.0) for _ in range(m)]
        for i in fx.range_constexpr(k // 512):
            off = lane * 8 + i * 512
            vec = (w + col * k + off).load(fx.BFloat16x8).to(fx.Float32)
            for r in fx.range_constexpr(m):
                act = (x + r * k + off).load(fx.BFloat16x8).to(fx.Float32)
                acc[r] = acc[r] + (act * vec).reduce("add")
        for r in fx.range_constexpr(m):
            for s in fx.range_constexpr(6):
                acc[r] = acc[r] + acc[r].shuffle_xor(1 << s, 64)
            if lane == 0:
                out[r * n + col] = fx.BFloat16(acc[r])
    # Specialize at compile time before testing the block index on device.
    if fx.const_expr(quant):  # noqa: SIM102
        if col >= n:
            row = col - n
            start = row * 2048 + lane * 8
            peak = fx.Float32(1.0e-10)
            vals = []
            for i in fx.range_constexpr(4):
                v = (x + start + i * 512).load(fx.BFloat16x8).to(fx.Float32)
                vals.append(v)
                peak = fx.max(peak, fx.math.absf(v).reduce("max"))
            for s in fx.range_constexpr(6):
                peak = fx.max(peak, peak.shuffle_xor(1 << s, 64))
            scale = peak * (1.0 / 127.0)
            inv = 127.0 / peak
            for i in fx.range_constexpr(4):
                q = fx.math.roundeven(vals[i] * inv).to(fx.Int8)
                (xq + start + i * 512).store(q)
            if lane == 0:
                xs[row] = scale
                if fx.const_expr(n == 257):
                    ids[row * 9 + 8] = fx.Int32(256)


@fc.jit
def _project_launch(
    x: fx.Pointer,
    w: fx.Pointer,
    out: fx.Pointer,
    xq: fx.Pointer,
    xs: fx.Pointer,
    ids: fx.Pointer,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    quant: fx.Constexpr,
    stream: fx.Stream = fx.Stream(None),  # noqa: B008 - FlyDSL stream placeholder
):
    _project(x, w, out, xq, xs, ids, m, n, k, quant).launch(
        grid=(n + m * quant, 1, 1), block=(64, 1, 1), stream=stream
    )


def project(x, w, quant=False, ids=None):
    m = x.shape[0]
    n, k = w.shape
    if quant and (k != 2048 or (n == 257 and ids is None)):
        raise ValueError(
            "Quantized segments require 2048 inputs and router ids for N=257"
        )
    out = x.new_empty((m, n))
    xq = torch.empty_like(x, dtype=torch.int8) if quant else out
    xs = x.new_empty((m, 1), dtype=torch.float32) if quant else out
    launch(
        _project_launch,
        (x, w, out, xq, xs, ids if ids is not None else out),
        (m, n, k, quant),
    )
    return (out, xq, xs) if quant else out
