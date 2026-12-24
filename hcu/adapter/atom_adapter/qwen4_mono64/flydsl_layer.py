# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""FlyDSL code generation for a 64-CTA gfx938 decoder layer with four-row tiles."""

import logging
from time import perf_counter
from types import SimpleNamespace

import flydsl.compiler as fc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl, arith, llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.compiler.extern_link import ExternFunction

if __package__:
    from . import QSA_BYTES, SHORT_PAGES, CANDIDATE_KEYS
else:
    # Also support the prebuilt backend's direct script invocation.
    from hcu.adapter.atom_adapter.qwen4_mono64 import (
        QSA_BYTES,
        SHORT_PAGES,
        CANDIDATE_KEYS,
    )

I32, I64, F, B = fx.Int32, fx.Int64, fx.Float32, fx.BFloat16
trace = ASTRewriter.transform
# DTK's device library supplies the same convergent barrier as this_grid().sync().
# Only the cooperative module launcher in flydsl_runtime.py may dispatch this code.
grid = ExternFunction("__ockl_grid_sync", [], "void")


def ptr(address, dtype=B):
    return fx.inttoptr(
        fx.PointerType.get(
            dtype.ir_type,
            fx.AddressSpace.Global,
            {B: 2, fx.Int8: 1, I32: 4, F: 4, I64: 8}[dtype],
        ),
        address,
    )


def fields(scratch):
    # Same contiguous byte layout as Work/QWork and check_qwen4_mono64.views. The subclass
    # starts after the base's 16-byte alignment padding.
    values = {}
    offset = 0
    for name, dtype, size in (
        ("norm", B, 32768),
        ("low", B, 1024),
        ("mix", B, 8192),
        ("inj", B, 16),
        ("h1", B, 32768),
        ("xq", fx.Int8, 8192),
        ("xs", F, 4),
        ("proj", B, 49152),
        ("ba", B, 256),
        ("cv", B, 32768),
        ("core", B, 16384),
        ("reserved", B, 8192),  # HIP diagnostic slot, unused by FlyDSL
        ("logits", B, 1028),
        ("ids", I32, 36),
        ("prob", F, 36),
        ("mid", B, 18432),
        ("mq", fx.Int8, 18432),
        ("ms", F, 36),
        ("index", B, 2560),
        ("iq", B, 2048),
        ("rank", I64, 8192),
        ("selected", I32, 8204),
    ):
        if name == "index":
            offset = (offset + 15) // 16 * 16
            assert offset == 429040
        # Reuse dead HC and attention fields for FP32 expert partials.
        # Leave the residual, injection coefficients and route data live.
        if name == "norm":
            values["first"] = ptr(scratch, F)
        if name == "inj":
            assert 9 * 2048 * 4 <= offset
        if name == "xq":
            start = offset
            values["rest"] = ptr(scratch + I64(offset), F)
        if name == "logits":
            assert start + 27 * 2048 * 4 <= offset
        values[name] = ptr(scratch + I64(offset), dtype)
        offset += size * {B: 2, fx.Int8: 1, I32: 4, F: 4, I64: 8}[dtype]
    assert (offset + 15) // 16 * 16 == QSA_BYTES
    values["candidates"] = ptr(scratch + I64(QSA_BYTES), I64)
    return SimpleNamespace(**values)


def sig(x):
    return F(1.0) / (F(1.0) + (-x * 1.4426950408889634).exp2())


def bf(x):
    return F(B(x))


def exchange(x, i):
    if i == 32:
        return x.shuffle_xor(32, 64)
    is_f = isinstance(x, F)
    bits = x.bitcast(I32) if is_f else I32(x)
    if i in (16, 4):
        v = I32(
            rocdl.ds_swizzle(
                I32.ir_type, bits.ir_value(), I32(31 + (i << 10)).ir_value()
            )
        )
    else:
        ctrl = {8: 0x128, 2: 0x4E, 1: 0xB1}[i]
        v = I32(
            rocdl.update_dpp(
                I32.ir_type, bits.ir_value(), bits.ir_value(), ctrl, 15, 15, False
            )
        )
    return v.bitcast(F) if is_f else v


def reduce_wave(x, width=64, maximum=False):
    for i in (32, 16, 8, 4, 2, 1):
        if i < width:
            y = exchange(x, i)
            x = fx.max(x, y) if maximum else x + y
    return x


def reduce_stride(x, stride):
    for i in (8, 4, 2, 1):
        x = x + exchange(x, i * stride)
    return x


@trace
def block_reduce(a, x, maximum):
    part = reduce_wave(x, 64, maximum)
    if a.lane == 0:
        a.lds[a.t // 64] = part
    fx.gpu.barrier()
    return reduce_wave(a.lds[a.lane % 16], 16, maximum)


def stage_bf16(a, x, chunks):
    # Vector loads coalesce the four rows. The subsequent MMACs read
    # the same activation fragments in many lanes and waves of this CTA.
    tile = fx.recast_iter(B, a.lds)
    for i in range(chunks):
        base = a.t * 8 + i * 8192
        (tile + base).store((x + base).load(fx.BFloat16x8))
    fx.gpu.barrier()
    return tile


def packed_mmac(w, x, lane, k):
    # One 16x16 BF16 matrix instruction for every 16 channels. DTK
    # exposes two extra immediate operands. Both are disabled here.
    flag = arith.constant(ir.IntegerType.get_signless(1), 0)
    acc = fx.full((4,), 0.0, F)
    for i in range(k // 32):
        off = (lane // 16) * 8 + i * 32
        u = (w + lane * 8 + i * 512).load(fx.BFloat16x8).bitcast(fx.Int16)
        v = (x + off).load(fx.BFloat16x8).bitcast(fx.Int16)
        for j in (0, 4):
            acc = fx.Vector(
                rocdl.mmac_f32_16x16x16_bf16(
                    acc.type, [u[j : j + 4], v[j : j + 4], acc, flag, flag]
                )
            )
    return acc


def dot4(x, y, z):
    return I32(
        rocdl.sdot4_(I32.ir_type, x.ir_value(), y.ir_value(), z.ir_value(), clamp=False)
    )


def dot(x, w, lane, k, width=64):
    a = I32(0)
    for j in range(k // (width * 16)):
        off = (lane % width + j * width) * 16
        u = (x + off).load(fx.Int8x16).bitcast(I32)
        v = (w + off).load(fx.Int8x16).bitcast(I32)
        for i in range(4):
            a = dot4(u[i], v[i], a)
    return reduce_wave(a, width)


def quant(x, scale):
    # The per-row max defines the range [-127, 127].
    return fx.Int8(I32(fx.math.roundeven(x / scale)))


@trace
def hc_norm(a, h, norm):
    t, b, s = a.t, a.b, a.s
    if b < 16:
        offset = b * 2048 + t
        x, y = F(h[offset]), F(h[offset + 1024])
        inv = fx.math.rsqrt(block_reduce(a, x * x + y * y, False) / 2048.0 + 1.0e-6)
        s.norm[offset] = B(x * inv * (F(norm[offset % 8192]) + 1.0))
        s.norm[offset + 1024] = B(y * inv * (F(norm[offset % 8192 + 1024]) + 1.0))


@trace
def hc_down(a, down, panels):
    # Reuse the entire 64 KiB input tile across three eight-column
    # panels in batch mode. Finish all reads before staging partials.
    t, b, lane, s = a.t, a.b, a.lane, a.s
    if b < 33 // panels:
        part, j = t // 128, t % 128
        stream, row = lane // 4 % 4, lane // 16
        off = stream * 2048 + part * 256
        tile = stage_bf16(a, s.norm, 4)
        acc = [
            packed_mmac(
                down
                + (fx.min((b * panels + q) * 2 + j // 64, I32(64)) * 8 + part) * 4096,
                tile + (lane % 4) * 8192 + off,
                lane,
                256,
            )
            for q in range(panels)
        ]
        fx.gpu.barrier()
        for q in fx.range_constexpr(panels):
            a.lds[q * 1024 + t] = acc[q][stream]
        fx.gpu.barrier()
        for q in fx.range_constexpr(panels):
            col = (b * panels + q) * 8 + j // 64 * 4 + lane % 4
            if part == 0:
                z = F(0.0)
                for i in fx.range_constexpr(8):
                    z = z + a.lds[q * 1024 + j + i * 128]
                z = z + exchange(z, 4)
                z = z + exchange(z, 8)
                if stream == 0:
                    if col < 256:
                        v = bf(z) * 0.25
                        s.low[row * 256 + col] = B(v * sig(v))
                    else:
                        if col < 260:
                            s.inj[row * 4 + col - 256] = B(z)


def mmac_source(scratch, size, count, lane):
    # With LIT=LTS=0, lane%16 selects an input token. Accumulator i
    # returns row lane//16 of request i. Duplicate a valid source in
    # unused columns and mask their stores for two or three requests.
    return fields(scratch + I64(fx.min(lane % 16 // 4, count - 1)) * size)


@trace
def mix_streams(s, lane, c, acc):
    col = c + (lane // 4 % 4) * 2048
    m = sig(bf(acc)) * F(s.norm[lane // 16 * 8192 + col])
    m = m + exchange(m, 4)
    m = m + exchange(m, 8)
    if lane % 16 < 4:
        s.mix[lane // 16 * 2048 + c] = B(m * 0.25)


@trace
def batch_hc_up(a, up, scratch, size, count):
    # 512 panels, eight waves per CTA. Use all four accumulator slots.
    lane = a.lane
    if a.t < 512:
        wave = a.b * 8 + a.t // 64
        src = mmac_source(scratch, size, count, lane)
        acc = packed_mmac(up + wave * 4096, src.low + (lane % 4) * 256, lane, 256)
        for i in fx.range_constexpr(4):
            if i < count:
                dst = fields(scratch + I64(i) * size)
                mix_streams(dst, lane, wave * 4 + lane % 4, acc[i])


@trace
def hc_up(a, up):
    t, b, lane, s = a.t, a.b, a.lane, a.s
    if b < 32:
        shared = fx.recast_iter(B, a.lds)
        shared[t] = s.low[t]
        fx.gpu.barrier()
        c = a.wave * 4 + lane % 4
        acc = packed_mmac(up + a.wave * 4096, shared + (lane % 4) * 256, lane, 256)
        mix_streams(s, lane, c, acc[0])


@trace
def hc_quant(a, w, dst, n):
    t, b, s = a.t, a.b, a.s
    if b < 4:
        i = b * 2048 + t
        x, y = F(s.mix[i]), F(s.mix[i + 1024])
        peak = block_reduce(a, fx.max(fx.math.absf(x), fx.math.absf(y)), True)
        sc = (peak > 0.0).select(peak / 127.0, F(1.0))
        if t == 0:
            s.xs[b] = sc
        s.xq[i] = quant(x, sc)
        s.xq[i + 1024] = quant(y, sc)
    # CTA 4 onward consumes the same BF16 mix independently.
    rows(a, s.mix, w, dst, n, 2048)


@trace
def rows(a, x, w, dst, n, k):
    # Assign one wave per K slice, then let slice zero merge FP32 partials.
    t, lane, b = a.t, a.lane, a.b
    if (b >= 4) & ((b - 4) * 16 < n):
        c = (b - 4) * 16 + lane % 16
        offset = t // 64 * (k // 16)
        woff = (c // 16) * 32768 + t // 64 * 2048
        tile = stage_bf16(a, x, 1)
        v = packed_mmac(
            w + woff,
            tile + (lane % 4) * k + offset,
            lane,
            k // 16,
        )
        fx.gpu.barrier()
        a.lds[t] = v[0]
        fx.gpu.barrier()
        if (t < 64) & (c < n):
            y = F(0.0)
            for j in fx.range_constexpr(16):
                y = y + a.lds[j * 64 + lane]
            dst[lane // 16 * n + c] = B(y)


@trace
def project(a, w, scales, n):
    s, lane = a.s, a.lane
    # A wave consumes all four activation rows for each of its output
    # columns. Keep the 32 packed words per lane live across columns.
    xs = [(s.xq + i * 1024 + lane * 16).load(fx.Int8x16).bitcast(I32) for i in range(8)]
    for j in fx.range(n // 1024):
        c = a.wave + j * 1024
        acc = [I32(0) for _ in range(4)]
        for m in fx.range_constexpr(2):
            off = lane * 16 + m * 1024
            wt = (w + c * 2048 + off).load(fx.Int8x16).bitcast(I32)
            for r in fx.range_constexpr(4):
                v = xs[2 * r + m]
                for q in fx.range_constexpr(4):
                    acc[r] = dot4(v[q], wt[q], acc[r])
        for r in fx.range_constexpr(4):
            acc[r] = acc[r] + exchange(acc[r], 32)
            acc[r] = acc[r] + exchange(acc[r], 16)
        # Fold the row pairs into opposite 8-lane groups. Then fold
        # again into 4-lane groups. Lanes 0, 4, 8 and 12 write rows
        # 0, 2, 1 and 3 respectively, each with its own scale.
        z0 = (lane % 16 < 8).select(acc[0], acc[1])
        z1 = (lane % 16 < 8).select(acc[2], acc[3])
        z0 = z0 + exchange((lane % 16 < 8).select(acc[1], acc[0]), 8)
        z1 = z1 + exchange((lane % 16 < 8).select(acc[3], acc[2]), 8)
        z = (lane % 8 < 4).select(z0, z1) + exchange((lane % 8 < 4).select(z1, z0), 4)
        z = reduce_wave(z, 4)
        r = lane % 16 // 8 + lane % 8 // 4 * 2
        if lane < 16:
            if lane % 4 == 0:
                s.proj[r * 12288 + c] = B(F(z) * s.xs[r] * scales[c])


# The route table stays live below word 5120. A 16-byte pad shifts
# adjacent tokens into different LDS banks.
ACT_WORD = 5120
assert ACT_WORD * 4 + 16 * 2064 <= 65536


@trace
def stage_int8(a, scratch, size, count):
    act = fx.recast_iter(fx.Int8, a.lds + ACT_WORD)
    for z in fx.range_constexpr(2):
        token = a.t // 128 + z * 8
        tn = fields(scratch + I64(fx.min(token // 4, count - 1)) * size)
        idx = a.t % 128 * 16
        (act + token * 2064 + idx).store(
            (tn.xq + token % 4 * 2048 + idx).load(fx.Int8x16)
        )
    fx.gpu.barrier()
    return act + a.lane % 16 * 2064


@trace
def batch_project(a, w, scales, n, scratch, size, count):
    # One wave per 16 channels. A is the raw INT8 [N, 2048] matrix,
    # B contains up to 16 tokens. The four accumulators own one token
    # from each request at the same position within the verify window.
    lane = a.lane
    waves = n // 1024
    x = stage_int8(a, scratch, size, count)
    if a.t // 64 < waves:
        c = (a.b * waves + a.t // 64) * 16 + lane % 16
        acc = fx.full((4,), 0, I32)
        for i in fx.range_constexpr(32):
            off = lane // 16 * 16 + i * 64
            u = weight_fragment(w, c, 2048, lane, i)
            v = (x + off).load(fx.Int8x16).bitcast(I32)
            acc = mmac_pair(u, v, acc)
        for i in fx.range_constexpr(4):
            if i < count:
                dst = fields(scratch + I64(i) * size)
                r = lane // 16
                dst.proj[r * 12288 + c] = B(F(acc[i]) * dst.xs[r] * scales[c])


@trace
def batch_output(a, w, h, scratch, size, count):
    # Preserve the original eight-way K partition and FP32 sum order.
    # Each accumulator corresponds to a different request. The final
    # reduction consumes just 16 KiB of the existing shared allocation.
    t, lane, b = a.t, a.lane, a.b
    part = t // 128
    src = mmac_source(scratch, size, count, lane)
    v = packed_mmac(
        w + (b * 16 + t // 64 % 2 * 8 + part) * 8192,
        src.core + (lane % 4) * 4096 + part * 512,
        lane,
        512,
    )
    for i in fx.range_constexpr(4):
        a.lds[t + i * 1024] = v[i]
    fx.gpu.barrier()
    if t < count * 128:
        req = t // 128
        col = b * 32 + t % 128 // 64 * 16 + lane % 16
        s = fields(scratch + I64(req) * size)
        y = F(0.0)
        for j in fx.range_constexpr(8):
            y = y + a.lds[req * 1024 + t % 128 + j * 128]
        inject(s, h + req * 32768, s.h1, lane // 16 * 2048 + col, y)


def inject(s, h, out, i, y):
    r = i // 2048
    for stream in range(4):
        j = r * 8192 + stream * 2048 + i % 2048
        out[j] = B(F(h[j]) + bf(y) * (2.0 * sig(F(s.inj[r * 4 + stream]) * 0.25)))


@trace
def output_projection(a, w, h):
    t, lane, b, s = a.t, a.lane, a.b, a.s
    part = t // 128
    col = b * 32 + (t % 128) // 64 * 16 + lane % 16
    tile = stage_bf16(a, s.core, 2)
    v = packed_mmac(
        w + (b * 16 + t // 64 % 2 * 8 + part) * 8192,
        tile + (lane % 4) * 4096 + part * 512,
        lane,
        512,
    )
    fx.gpu.barrier()
    a.lds[t] = v[0]
    fx.gpu.barrier()
    if t < 128:
        y = F(0.0)
        for j in fx.range_constexpr(8):
            y = y + a.lds[t + j * 128]
        inject(s, h, s.h1, lane // 16 * 2048 + col, y)
    grid()


@trace
def route(a):
    b, lane, s = a.b, a.lane, a.s
    if (b < 4) & (a.t < 64):
        # A single integer key includes the tie break by ascending expert ID.
        keys = []
        for j in fx.range_constexpr(4):
            idx = j * 64 + lane
            bits = F(s.logits[b * 257 + idx]).bitcast(I32).shrui(I32(16))
            bits = (bits == 32768).select(I32(0), bits)
            order = (bits >= 32768).select(bits ^ 65535, bits ^ 32768)
            keys.append(order * 256 + 255 - idx)
        high = F(0.0)
        total = F(0.0)
        value = F(0.0)
        for j in fx.range_constexpr(8):
            key = reduce_wave(
                fx.max(fx.max(keys[0], keys[1]), fx.max(keys[2], keys[3])), 64, True
            )
            order = key // 256
            bits = (order >= 32768).select(order ^ 32768, order ^ 65535)
            z = (bits << 16).bitcast(F)
            for i in fx.range_constexpr(4):
                keys[i] = (key == keys[i]).select(I32(0), keys[i])
            if fx.const_expr(j == 0):
                high = z
            e = ((z - high) * 1.4426950408889634).exp2()
            total = total + e
            value = (lane == j).select(e, value)
            if lane == j:
                s.ids[b * 9 + j] = 255 - key % 256
        if lane < 8:
            s.prob[b * 9 + lane] = value / total
        if lane == 8:
            s.ids[b * 9 + 8] = I32(256)
            s.prob[b * 9 + 8] = sig(F(s.logits[b * 257 + 256]))


@trace
def expert_up(a, gu, gs):
    b, lane, s = a.b, a.lane, a.s
    if b < 63:
        j = a.wave // 28
        r = j // 9
        expert = s.ids[j]
        sx = s.xs[r]
        for c in fx.range(a.wave % 28, 512, 28):
            row = expert * 1024 + c
            g = F(dot(s.xq + r * 2048, gu + row * 2048, lane, 2048)) * sx * gs[row]
            u = (
                F(dot(s.xq + r * 2048, gu + (row + 512) * 2048, lane, 2048))
                * sx
                * gs[row + 512]
            )
            if lane == 0:
                s.mid[j * 512 + c] = B(g * sig(g) * u)


@trace
def expert_quant(a):
    b, t, s = a.b, a.t, a.s
    if b < 36:
        i = b * 512 + t % 512
        x = F(s.mid[i])
        peak = block_reduce(a, fx.math.absf(x), True)
        sc = (peak > 0.0).select(peak / 127.0, F(1.0))
        if t == 0:
            s.ms[b] = sc
        if t < 512:
            s.mq[i] = quant(x, sc)


@trace
def expert_down(a, down, ds, out):
    lane, s = a.lane, a.s
    ys = [F(0.0) for _ in range(2)]
    first = a.wave * 8 + lane // 16
    # Keep two adjacent output groups live across the same nine routes.
    # Full unrolling keeps nine expert tiles live on newer clang-22 builds.
    for j in fx.range(9, unroll=1):
        r = first // 2048 * 9 + j
        row = s.ids[r] * 2048 + first % 2048
        for part in fx.range_constexpr(2):
            c = row + part * 4
            val = dot(s.mq + r * 512, down + c * 512, lane, 512, 16)
            ys[part] = ys[part] + F(val) * s.ms[r] * ds[c] * s.prob[r]
    if lane % 16 == 0:
        for part in fx.range_constexpr(2):
            inject(s, s.h1, out, first + part * 4, ys[part])


def prefix_count(flag, lane):
    # Inclusive sum over each power-of-two group and an exclusive prefix.
    total, before = flag, I32(0)
    for shift in (1, 2, 4, 8, 16, 32):
        other = exchange(total, shift)
        before = before + ((lane & shift) != 0).select(other, I32(0))
        total = total + other
    return before, total


# LDS words [0, 16) are used by expert_quant. The route map is indexed
# by (token, expert) and stores a local route in [0, 36), or -1.
ROUTES = 64
PRESENT = ROUTES + 16 * 257
EXPERTS = PRESENT + 256
assert EXPERTS + 258 <= ACT_WORD


@trace
def expert_table(a, scratch, size, count):
    # Build the same compact expert list independently on each CTA. The
    # first 16 FP32 words remain available for expert_quant's reduction.
    t = a.t
    lds = fx.recast_iter(I32, a.lds)
    slots = lds + ROUTES
    flags = lds + PRESENT
    ids = lds + EXPERTS
    for i in fx.range_constexpr(5):
        j = i * 1024 + t
        if j < 16 * 257:
            slots[j] = I32(-1)
    fx.gpu.barrier()
    if t < count * 36:
        s = fields(scratch + I64(t // 36) * size)
        # Top-8 IDs are distinct, and 256 is the fixed shared expert.
        slots[(t // 9) * 257 + s.ids[t % 36]] = t % 36
    fx.gpu.barrier()
    if t < 256:
        last = I32(-1)
        for i in fx.range_constexpr(16):
            last = fx.max(last, slots[i * 257 + t])
        flags[t] = (last >= 0).select(I32(1), I32(0))
    fx.gpu.barrier()
    if t < 64:
        n = I32(0)
        for i in fx.range_constexpr(4):
            n = n + flags[t * 4 + i]
        j, total = prefix_count(n, t)
        for i in fx.range_constexpr(4):
            present = flags[t * 4 + i]
            if present != 0:
                ids[j] = t * 4 + i
            j = j + present
        if t == 0:
            ids[total] = I32(256)
            ids[257] = total + 1
    fx.gpu.barrier()


def weight_fragment(w, row, k, lane, step):
    # Adjacent lanes load consecutive 16-byte pieces of a 64-byte row.
    # MMAC needs lane%16 to select the row and lane//16 the K fragment.
    src = row - lane % 16 + lane // 4
    off = I64(src) * k + I64(lane % 4 * 16) + step * 64
    vec = (w + off).load(fx.Int8x16).bitcast(I32)
    idx = (lane % 16 * 4 + lane // 16) * 4
    vals = [
        I32(rocdl.ds_bpermute(I32.ir_type, idx.ir_value(), vec[i].ir_value()))
        for i in range(4)
    ]
    return fx.Vector.from_elements(vals)


def mmac_pair(u, v, acc):
    flag = arith.constant(ir.IntegerType.get_signless(1), 0)
    for j in (0, 2):
        acc = fx.Vector(
            rocdl.mmac_i32_16x16x32_i8(
                acc.type, [u[j : j + 2], v[j : j + 2], acc, flag, flag, flag]
            )
        )
    return acc


@trace
def grouped_up(a, gu, gs, scratch, size, count):
    # Two CTAs per active expert, each producing 256 channels. One MMAC
    # evaluates a 16-channel panel for all tokens using one weight panel.
    lane = a.lane
    lds = fx.recast_iter(I32, a.lds)
    x = stage_int8(a, scratch, size, count)
    for task in fx.range(a.b, lds[EXPERTS + 257] * 2, 64, unroll=1):
        e = lds[EXPERTS + task // 2]
        c = task % 2 * 256 + a.t // 64 * 16 + lane % 16
        row = e * 1024 + c
        g = fx.full((4,), 0, I32)
        u = fx.full((4,), 0, I32)
        for i in fx.range_constexpr(32):
            off = lane // 16 * 16 + i * 64
            v = (x + off).load(fx.Int8x16).bitcast(I32)
            w0 = weight_fragment(gu, row, 2048, lane, i)
            w1 = weight_fragment(gu, row + 512, 2048, lane, i)
            g = mmac_pair(w0, v, g)
            u = mmac_pair(w1, v, u)
        for i in fx.range_constexpr(4):
            r = lane // 16
            j = lds[ROUTES + (i * 4 + r) * 257 + e]
            if j >= 0:
                s = fields(scratch + I64(i) * size)
                gate = F(g[i]) * s.xs[r] * gs[row]
                up = F(u[i]) * s.xs[r] * gs[row + 512]
                s.mid[j * 512 + c] = B(gate * sig(gate) * up)


@trace
def grouped_down(a, down, ds, scratch, size, count):
    lane = a.lane
    lds = fx.recast_iter(I32, a.lds)
    for task in fx.range(a.b, lds[EXPERTS + 257] * 8, 64, unroll=1):
        e = lds[EXPERTS + task // 8]
        c = task % 8 * 256 + a.t // 64 * 16 + lane % 16
        row = e * 2048 + c
        act = fx.recast_iter(fx.Int8, a.lds + ACT_WORD)
        fx.gpu.barrier()
        if a.t < 512:
            token = a.t // 32
            slot = lds[ROUTES + token * 257 + e]
            tn = fields(scratch + I64(fx.min(token // 4, count - 1)) * size)
            idx = a.t % 32 * 16
            (act + token * 528 + idx).store(
                (tn.mq + fx.max(slot, I32(0)) * 512 + idx).load(fx.Int8x16)
            )
        fx.gpu.barrier()
        x = act + lane % 16 * 528
        acc = fx.full((4,), 0, I32)
        for i in fx.range_constexpr(8):
            off = lane // 16 * 16 + i * 64
            v = (x + off).load(fx.Int8x16).bitcast(I32)
            w = weight_fragment(down, row, 512, lane, i)
            acc = mmac_pair(w, v, acc)
        for i in fx.range_constexpr(4):
            r = lane // 16
            j = lds[ROUTES + (i * 4 + r) * 257 + e]
            if j >= 0:
                s = fields(scratch + I64(i) * size)
                val = F(acc[i]) * s.ms[j] * ds[row]
                if r == 0:
                    s.first[j * 2048 + c] = val
                else:
                    s.rest[(j - 9) * 2048 + c] = val


@trace
def combine(a, out):
    s = a.s
    i = a.b * 1024 + a.t
    r = i // 2048
    # Keep the original top-8 order, with the shared expert last.
    y = F(0.0)
    for j in fx.range_constexpr(9):
        v = F(0.0)
        if r == 0:
            v = s.first[j * 2048 + i % 2048]
        else:
            v = s.rest[((r - 1) * 9 + j) * 2048 + i % 2048]
        y = y + v * s.prob[r * 9 + j]
    inject(s, s.h1, out, i, y)


@trace
def convolve(a, conv, taps, slot, accepted, width):
    if a.t < width:
        ch = a.b * width + a.t
        hist = conv + I64(slot) * 49152 + ch
        v = [F(hist[(accepted - 1 + j) * 8192]) for j in range(3)]
        v.extend([F(a.s.proj[j * 12288 + ch]) for j in range(4)])
        for r in fx.range_constexpr(4):
            y = F(0.0)
            for i in fx.range_constexpr(4):
                y = y + bf(v[r + i] * F(taps[ch * 4 + i]))
            a.s.cv[r * 8192 + ch] = B(y * sig(y))
        for i in fx.range_constexpr(6):
            hist[i * 8192] = B(v[i + 1])


def replay_address(slots, accepted, pos, count):
    slot, n = slots[0], accepted[0]
    valid = (slot >= 0) & (I64(slot) < count) & (n >= 1) & (n <= 4)
    h = fx.max(I32(0), pos[valid.select(slot, I32(0))])
    valid = valid & (h <= 12)
    slot = valid.select(slot, I32(0))
    h = valid.select(h, I32(0))
    return slot, n, valid, h


@trace
def batch_convolution(a, taps, conv, slots, accepted, pos, count):
    slot, n, valid, h = replay_address(slots, accepted, pos, count)
    if valid:
        convolve(a, conv, taps, slot, n, 1024)


@trace
def delta(
    a,
    taps,
    alog,
    bias,
    norm,
    conv,
    state,
    rk,
    ru,
    rg,
    slots,
    accepted,
    pos,
    count,
    parallel,
):
    t, lane, b, s = a.t, a.lane, a.b, a.s
    if fx.const_expr(not parallel):
        grid()
    slot, n, valid, h = replay_address(slots, accepted, pos, count)
    # Batch convolution uses a separate eight-CTA stage per request.
    if fx.const_expr(not parallel):
        if valid:
            convolve(a, conv, taps, slot, n, 128)

    # Each lane handles one column for B1 or two adjacent columns
    # for B2-4. A batch CTA owns a whole head, so each request only
    # needs 32 CTAs. Keep the same 16-lane reduction for each column.
    cols = 2 if fx.const_expr(parallel) else 1
    head = b // (2 // cols)
    v = b % (2 // cols) * 64 + (t // 64 * 4 + t % 4) * cols
    p = lane // 4
    owner = (b % (2 // cols)) == 0
    sh = I64(slot) * 32 + I64(head)
    stptr = state + sh * 16384 + v
    keys = rk + sh * 2048
    values = ru + sh * 2048
    gates = rg + sh * 16
    st = [stptr[(i * 16 + p) * 128 + z] for z in range(cols) for i in range(8)]
    for i in fx.range_constexpr(2):
        j = t + i * 1024
        if j < h * 128:
            a.lds[1024 + j] = F(keys[j])
    # K uses [1024, 2560), V uses at most [3072, 4608). Replay
    # decays and four gates, betas and step decays follow them.
    if fx.const_expr(parallel):
        for half in fx.range_constexpr(2):
            vi = t + half * 1024
            if vi < h * 128:
                a.lds[3072 + vi] = F(values[vi])
    else:
        if t < h * 64:
            a.lds[3072 + t] = F(values[t // 64 * 128 + b % 2 * 64 + t % 64])
    if t < h:
        a.lds[5024 + t] = (gates[t] * 1.4426950408889634).exp2()
    # The whole CTA uses the same four (gate, beta, decay) triples.
    if t < 4:
        z = F(s.ba[t * 64 + 32 + head]) + F(bias[head])
        soft = (z > 20.0).select(z, fx.math.log1p((z * 1.4426950408889634).exp2()))
        g = -(F(alog[head]) * 1.4426950408889634).exp2() * soft
        a.lds[5124 + t] = g
        a.lds[5128 + t] = bf(sig(F(s.ba[t * 64 + head])))
        a.lds[5132 + t] = (g * 1.4426950408889634).exp2()
    fx.gpu.barrier()
    for j in fx.range(h):
        decay = a.lds[5024 + j]
        us = [a.lds[3072 + j * 64 * cols + v % (64 * cols) + z] for z in range(cols)]
        st = [
            st[z * 8 + i] * decay + a.lds[1024 + j * 128 + i * 16 + p] * us[z]
            for z in range(cols)
            for i in range(8)
        ]
    if h > 8:
        for z in fx.range_constexpr(cols):
            for i in fx.range_constexpr(8):
                stptr[(i * 16 + p) * 128 + z] = st[z * 8 + i]
    if fx.const_expr(not parallel):
        # Both single-request slices must finish reading K/g before
        # the first slice overwrites them. Batch heads are CTA-local.
        grid()
    if t < 256:
        for j in fx.range_constexpr(2):
            c = t // 64 * 8192 + j * 2048 + head // 2 * 128 + lane
            x, y = F(s.cv[c]), F(s.cv[c + 64])
            scale = fx.math.rsqrt(reduce_wave(x * x + y * y) + 1.0e-6)
            if fx.const_expr(j == 0):
                scale = scale * 0.08838834764831845
            off = j * 512 + t // 64 * 128 + lane
            a.lds[off] = x * scale
            a.lds[off + 64] = y * scale
        for z in fx.range_constexpr(cols):
            vi = t + z * 256
            a.lds[5136 + vi] = F(
                s.cv[vi // (64 * cols) * 8192 + 4096 + b * 64 * cols + vi % (64 * cols)]
            )
    fx.gpu.barrier()
    base = (h > 8).select(I32(0), h)
    if valid:
        for r in fx.range_constexpr(4):
            gate = a.lds[5124 + r]
            beta = a.lds[5128 + r]
            decay = a.lds[5132 + r]
            st = [q * decay for q in st]
            j = base + r
            for z in fx.range_constexpr(cols):
                sk = F(0.0)
                for i in fx.range_constexpr(8):
                    sk = sk + st[z * 8 + i] * a.lds[512 + r * 128 + i * 16 + p]
                u = beta * (
                    a.lds[5136 + r * 64 * cols + v % (64 * cols) + z]
                    - reduce_stride(sk, 4)
                )
                for i in fx.range_constexpr(8):
                    st[z * 8 + i] = (
                        st[z * 8 + i] + a.lds[512 + r * 128 + i * 16 + p] * u
                    )
                val = F(0.0)
                for i in fx.range_constexpr(8):
                    val = val + st[z * 8 + i] * a.lds[r * 128 + i * 16 + p]
                val = reduce_stride(val, 4)
                if p == 0:
                    values[j * 128 + v + z] = B(u)
                    s.core[r * 4096 + head * 128 + v + z] = B(val)
            if owner & (t < 128):
                keys[j * 128 + t] = B(a.lds[512 + r * 128 + t])
            if owner & (t == 0):
                gates[j] = gate
    if fx.const_expr(not parallel):
        grid()
        delta_norm(a, norm, valid)
        grid()


@trace
def delta_norm(a, norm, valid):
    b, lane, s = a.b, a.lane, a.s
    if b < 8:
        off = a.wave * 128 + lane
        x = valid.select(F(s.core[off]), F(0.0))
        y = valid.select(F(s.core[off + 64]), F(0.0))
        inv = fx.math.rsqrt(reduce_wave(x * x + y * y) / 128.0 + 1.0e-6)
        for i in fx.range_constexpr(2):
            j = off + i * 64
            z = bf(bf([x, y][i] * inv) * F(norm[j % 128]))
            s.core[j] = B(z * sig(F(s.proj[a.wave // 32 * 12288 + 8192 + j % 4096])))


def qargs(p, tile, active, stride, draft):
    return SimpleNamespace(
        qn=ptr(p[1]),
        kn=ptr(p[2]),
        iqn=ptr(p[3]),
        ikn=ptr(p[4]),
        cos=p[5],
        sin=p[6],
        raw=ptr(p[7]),
        compressed=ptr(p[8]),
        axes=p[9],
        active=active,
        stride=stride,
        k=ptr(p[10], B if draft else fx.Int8),
        v=ptr(p[11], B if draft else fx.Int8),
        ks=ptr(p[12], F),
        vs=ptr(p[13], F),
        table=ptr(p[14], I32) + tile * I32(p[20]),
        slots=ptr(p[15], I64) + tile * 4,
        cslots=ptr(p[16], I64) + tile * 4,
        logical=ptr(p[17], I64) + tile * 4,
        pos=p[18] + I64(tile) * 4 * p[23] * (p[24] + 1) * 4,
        pages=I32(p[19]),
        width=I32(p[20]),
        positions=p[21],
        axis_stride=p[22],
        token_stride=p[23],
        pos64=p[24],
        rope32=p[25],
    )


def is_draft(d):
    return d.k.type.element_type == B.ir_type


def entry(d, data, r):
    if is_draft(d):
        r = I32(r)
        return (r < d.active).select(data[fx.min(r, d.active - 1)], I64(-1))
    return data[r]


def active_row(d, row):
    return fx.min(row, d.active - 1) if is_draft(d) else row


@trace
def position(d, row, axis):
    row = active_row(d, row)
    i = I64(axis) * d.axis_stride + I64(row) * d.token_stride
    result = I64(0)
    if d.pos64 != 0:
        result = ptr(d.pos, I64)[i]
    else:
        result = I64(ptr(d.pos, I32)[i])
    return result


@trace
def rotate(d, lane, x, norm, pos, size):
    power = F(0.0)
    for j in fx.range_constexpr(size):
        power = power + x[j] * x[j]
    inv = fx.math.rsqrt(reduce_wave(power) / float(size * 64) + 1.0e-6)
    z = [bf(x[i] * inv * (F(1.0) + F(norm[i * 64 + lane]))) for i in range(size)]
    off = ((pos >= 0) & (pos < d.positions)).select(pos, I64(0)) * 32 + I64(lane % 32)
    c, s = F(0.0), F(0.0)
    if d.rope32 != 0:
        c, s = bf(ptr(d.cos, F)[off]), bf(ptr(d.sin, F)[off])
    else:
        c, s = F(ptr(d.cos)[off]), F(ptr(d.sin)[off])
    other = z[0].shuffle_xor(32, 64)
    z[0] = bf(bf(z[0] * c) + bf((lane < 32).select(-other, other) * s))
    return z


def encode(x):
    # Finite E4M3FN, including round-to-nearest-even in the subnormal range.
    a = fx.min(fx.math.absf(x), F(448.0))
    e = (a.bitcast(I32) >> 23) - 127
    scale = ((130 - fx.max(e, I32(-6))) << 23).bitcast(F)
    m = I32(fx.math.roundeven(a * scale)) + fx.max(I32(0), e + 6) * 8
    return fx.Int8((x < 0.0).select(m + 128, m))


def unpack_fp8(data, n):
    # gfx938 widens two E4M3FN values per instruction with no LDS lookup.
    words = data.bitcast(I32)
    ty = ir.VectorType.get([2], F.ir_type)
    vals = []
    for i in range(n // 4):
        for high in (False, True):
            pair = fx.Vector(rocdl.cvt_pk_f32_fp8(ty, words[i].ir_value(), high))
            vals.extend([pair[0], pair[1]])
    return vals


@trace
def store8(buf, scale, row, lane, x):
    peak = F(1.0e-12)
    for j in fx.range_constexpr(4):
        peak = fx.max(peak, fx.math.absf(x[j]))
    peak = reduce_wave(peak, 64, True)
    if lane == 0:
        scale[row] = peak / 448.0
    for i in fx.range_constexpr(4):
        buf[row * 256 + i * 64 + lane] = encode(x[i] * (F(448.0) / peak))


def store_kv(d, row, lane, k, v):
    if is_draft(d):
        for i in range(4):
            d.k[row * 256 + i * 64 + lane] = B(k[i])
            d.v[row * 256 + i * 64 + lane] = B(v[i])
    else:
        store8(d.k, d.ks, row, lane, k)
        store8(d.v, d.vs, row, lane, v)


@trace
def update(a, d):
    s, lane, w = a.s, a.lane, a.wave
    if w < 72:
        r, h = w // 18, w % 18
        offset = r * 12288 + 4096 + h * 256
        x = [F(s.proj[offset + i * 64 + lane]) for i in range(4)]
        p = position(d, r, lane % 32 % 3)
        if h < 16:
            q = rotate(d, lane, x, d.qn, p, 4)
            for i in fx.range_constexpr(4):
                s.proj[offset + i * 64 + lane] = B(q[i])
        else:
            slot = entry(d, d.slots, r)
            if (slot >= 0) & (slot < I64(d.pages) * 16):
                k = rotate(d, lane, x, d.kn, p, 4)
                v = [F(s.proj[offset + 512 + i * 64 + lane]) for i in range(4)]
                row = I32(slot) * 2 + h - 16
                store_kv(d, row, lane, k, v)
    if w < 16:
        r, h = w // 4, w % 4
        j = entry(d, d.slots, r)
        if (h == 0) & (j >= 0) & (j < I64(d.pages) * 16):
            for i in fx.range_constexpr(2):
                d.raw[j * 128 + i * 64 + lane] = s.index[r * 640 + 512 + i * 64 + lane]
            if (d.axes != 0) & (lane < 3):
                ptr(d.axes, I64)[j * 3 + lane] = position(d, r, lane)
        x = [F(s.index[r * 640 + h * 128 + i * 64 + lane]) for i in range(2)]
        q = rotate(d, lane, x, d.iqn, position(d, r, lane % 32 % 3), 2)
        for i in fx.range_constexpr(2):
            s.iq[w * 128 + i * 64 + lane] = B(q[i])


@trace
def pool(a, d):
    w, lane = a.wave, a.lane
    if w < 4:
        j = entry(d, d.cslots, w)
        if (j >= 0) & (j < I64(d.pages) * 4):
            x = []
            for i in fx.range_constexpr(2):
                y = F(0.0)
                for t in fx.range_constexpr(4):
                    y = y + F(d.raw[(j * 4 + t) * 128 + i * 64 + lane])
                x.append(bf(y * 0.25))
            p = entry(d, d.logical, w) - 3
            if d.axes != 0:
                p = ptr(d.axes, I64)[j * 12 + lane % 32 % 3]
            out = rotate(d, lane, x, d.ikn, p, 2)
            for i in fx.range_constexpr(2):
                d.compressed[j * 128 + i * 64 + lane] = B(out[i])


def length(d, r):
    p = entry(d, d.logical, r)
    return ((entry(d, d.slots, r) >= 0) & (p >= 0) & (p < d.width * 16)).select(
        I32(p) + 1, I32(0)
    )


def physical(d, r, t):
    page = d.table[
        active_row(d, r) * d.stride + fx.min(d.width - 1, fx.max(t, I32(0)) // 16)
    ]
    return ((t >= 0) & (t < d.width * 16) & (page >= 0) & (page < d.pages)).select(
        page * 16 + t % 16, I32(-1)
    )


@trace
def score_key(d, s, lane, r, n, col):
    # 17 low bits hold a reversed 1-based ID for up to 65536 groups.
    # Valid zero scores sort ahead of padding, with lower IDs first.
    slot = physical(d, r, col * 4)
    key = I64(0)
    if (col < n) & (slot >= 0):
        k = [F(d.compressed[(slot // 4) * 128 + i * 16 + lane % 16]) for i in range(8)]
        score = F(0.0)
        for h in fx.range_constexpr(4):
            q = [F(s.iq[r * 512 + h * 128 + i * 16 + lane % 16]) for i in range(8)]
            p = [k[i] * q[i] + k[i + 4] * q[i + 4] for i in range(4)]
            v = reduce_wave((p[0] + p[2]) + (p[1] + p[3]), 16)
            score = score + fx.max(v, F(0.0))
        key = I64(score.bitcast(I32)) * 131072 + I64(65536 - col)
    return key


@trace
def scores(a, d):
    lane, b, s = a.lane, a.b, a.s
    r = b // 16
    n = length(d, r) // 4
    for j in fx.range_constexpr(2):
        col = b % 16 * 64 + a.t // 16 + j * 1024
        key = score_key(d, s, lane, r, n, col)
        if lane % 16 == 0:
            s.rank[r * 2048 + col] = key


# Each 64-bit sorting key orders a nonnegative score, then the reversed
# group ID. Use two shuffles for each intra-wave compare/exchange.
def compare_key(lane, x, i, level, idx):
    hi = exchange(I32(x >> 32), i)
    lo = exchange(I32(x), i)
    y = (I64(hi) << 32) | (I64(lo) & 4294967295)
    choose_max = ((idx & level) == 0) != ((lane & i) != 0)
    return ((x > y) == choose_max).select(x, y)


def wave_sort(lane, x, level, idx, steps):
    for i in (32, 16, 8, 4, 2, 1):
        if i < steps:
            x = compare_key(lane, x, i, level, idx)
    return x


def sort_thread(t):
    # Keep lane masks local to this sort. Hoisting all the masks past
    # the request loop exceeds the scalar register budget on DTK 26.10.
    return I32(
        llvm.inline_asm(I32.ir_type, [t.ir_value()], "", "=v,0", has_side_effects=True)
    )


@trace
def sort_tile(a, buf, x, y):
    t = sort_thread(a.t)
    for k in fx.range_constexpr(1, 7):
        x = wave_sort(t % 64, x, 1 << k, t, 1 << k)
        y = wave_sort(t % 64, y, 1 << k, t + 1024, 1 << k)
    buf[t] = x
    buf[t + 1024] = y
    fx.gpu.barrier()
    for i in fx.range(6, 11):
        level = I32(2) << i
        for j in fx.range(i - 5):
            stride = I32(1) << (i - j)
            lo = t * 2 - (t & (stride - 1))
            hi = lo + stride
            x, y = buf[lo], buf[hi]
            same = (x > y) == ((lo & level) == 0)
            low, high = same.select(x, y), same.select(y, x)
            if stride == 64:
                low = wave_sort(t % 64, low, level, lo, 64)
                high = wave_sort(t % 64, high, level, hi, 64)
            buf[lo] = low
            buf[hi] = high
            fx.gpu.barrier()


def merge_pairs(a, buf, x, y):
    # The larger half of two oppositely ordered lists is bitonic.
    # Use disjoint LDS regions so a wave never overwrites a peer's input.
    t = sort_thread(a.t)
    x = (x > y).select(x, y)
    for j in (256, 128, 64):
        buf[t] = x
        fx.gpu.barrier()
        y = buf[t ^ j]
        x = ((x > y) == ((t & j) == 0)).select(x, y)
        buf = buf + 1024
    return wave_sort(t % 64, x, 2048, t, 64)


@trace
def merge_lists(a, buf, src):
    t = a.t
    pos = t + (t // 512) * 512
    x = merge_pairs(a, buf, src[pos], src[pos ^ 1023])
    buf[t + 3072] = x
    fx.gpu.barrier()
    y = buf[3072 + (t ^ 1023)]
    x = merge_pairs(a, buf, x, y)
    buf[t] = x
    fx.gpu.barrier()


@trace
def long_scores(a, d):
    # Each 16-lane group scores one key. A CTA sorts its first 2048
    # keys, then preserves the best 512 while adding 1536 at a time.
    b, t, s = a.b, a.t, a.s
    r = b // 16
    n = length(d, r) // 4
    start = b % 16 * 64
    buf = fx.recast_iter(I64, a.lds)
    # Across the row the first tile covers 32768 groups and each
    # subsequent tile covers another 16 * 1536 groups.
    tiles = 1 + fx.max(n - start - 32768 + 24575, I32(0)) // 24576
    for i in fx.range(tiles, unroll=1):
        for j in fx.range((i == 0).select(I32(0), I32(8)), 32, unroll=1):
            col = start + i * 24576 + j * 1024 + t // 16
            key = score_key(d, s, a.lane, r, n, col)
            if t % 16 == 0:
                buf[j * 64 + t // 16] = key
        fx.gpu.barrier()
        sort_tile(a, buf, buf[t], buf[t + 1024])
    if t < 512:
        s.candidates[b * 512 + t] = buf[t]


@trace
def merge_candidates(a):
    b, t, s = a.b, a.t, a.s
    buf = fx.recast_iter(I64, a.lds)
    # Four groups of four sorted lists per row. The final merge and
    # expansion reuse the short-context path after the next grid barrier.
    if b < 16:
        src = s.candidates + b * 2048
        merge_lists(a, buf, src)
        if t < 512:
            s.rank[b * 512 + t] = buf[t]


@trace
def select_rows(a, d):
    r, t, s = a.b, a.t, a.s
    if r < 4:
        n = length(d, r)
        groups = n // 4
        keep = fx.min(groups, I32(512)) * 4
        buf = fx.recast_iter(I64, a.lds)
        if groups > 512:
            src = s.rank + r * 2048
            if d.width > SHORT_PAGES:
                merge_lists(a, buf, src)
            else:
                sort_tile(a, buf, src[t], src[t + 1024])
        for i in fx.range_constexpr(3):
            col = t + i * 1024
            if col < 2051:
                tok = groups * 4 + col - keep
                if col < keep:
                    tok = col
                    if groups > 512:
                        tok = (65536 - (I32(buf[col // 4]) & 131071)) * 4 + col % 4
                s.selected[r * 2051 + col] = (tok < n).select(tok, I32(-1))


def read_key(d, offset):
    if is_draft(d):
        return [(d.k + offset + j * 8).load(fx.BFloat16x8) for j in range(2)]
    return (d.k + offset).load(fx.Int8x16)


def key_values(d, data):
    if is_draft(d):
        return [F(data[i // 8][i % 8]) for i in range(16)]
    return unpack_fp8(data, 16)


def read_value(d, offset):
    return (d.v + offset).load(fx.BFloat16x8 if is_draft(d) else fx.Int8x8)


def value_values(d, data):
    if is_draft(d):
        return [F(data[i]) for i in range(8)]
    return unpack_fp8(data, 8)


def kv_scale(d, scale, index):
    return F(1.0) if is_draft(d) else scale[index]


@trace
def attend(a, d):
    r, h, lane, t, s = a.b // 16, a.b % 16, a.lane, a.t, a.s
    n = length(d, r)
    count = fx.min(n // 4, I32(512)) * 4 + n % 4
    # Shared tile in 32-bit words. All 64 CTAs use the same layout.
    rows_local = fx.recast_iter(I32, a.lds)
    score = a.lds + 2052
    red = a.lds + 4104
    partial = a.lds + 4120
    for j in fx.range(t, count, 1024):
        slot = physical(d, r, s.selected[r * 2051 + j])
        rows_local[j] = (slot >= 0).select(slot * 2 + h // 8, I32(-1))
    fx.gpu.barrier()
    q = [
        F(s.proj[r * 12288 + 4096 + h * 256 + lane % 16 * 16 + i]) * (1.0 / 16)
        for i in range(16)
    ]
    peak = F(-1.0e30)
    # 64 groups of 16 lanes each gather four independent keys before
    # decoding FP8. Mask invalid slots after loading from a safe address.
    # Q is scaled BF16 and K is FP8. Keep the FP32 dot product in order.
    stop = count // 256 * 256
    for off in fx.range(t // 16, stop, 256):
        rows = [rows_local[off + j * 64] for j in range(4)]
        addr = [fx.max(row, I32(0)) for row in rows]
        parts = [read_key(d, addr[j] * 256 + lane % 16 * 16) for j in range(4)]
        scales = [kv_scale(d, d.ks, addr[j]) for j in range(4)]
        for j in fx.range_constexpr(4):
            kv = key_values(d, parts[j])
            y = F(0.0)
            for i in fx.range_constexpr(16):
                y = fx.math.fma(q[i], kv[i], y)
            z = (rows[j] >= 0).select(reduce_wave(y, 16) * scales[j], F(-1.0e30))
            peak = fx.max(peak, z)
            if lane % 16 == 0:
                score[off + j * 64] = z
    for j in fx.range(stop + t // 16, count, 64):
        row = rows_local[j]
        z = F(-1.0e30)
        if row >= 0:
            k = read_key(d, row * 256 + lane % 16 * 16)
            kv = key_values(d, k)
            y = F(0.0)
            for i in fx.range_constexpr(16):
                y = fx.math.fma(q[i], kv[i], y)
            z = reduce_wave(y, 16) * kv_scale(d, d.ks, row)
        peak = fx.max(peak, z)
        if lane % 16 == 0:
            score[j] = z
    peak = reduce_wave(peak, 64, True)
    if lane == 0:
        red[t // 64] = peak
    fx.gpu.barrier()
    peak = reduce_wave(red[lane % 16], 64, True)
    fx.gpu.barrier()
    denom = F(0.0)
    for j in fx.range(t, count, 1024):
        row = rows_local[j]
        e = (row >= 0).select(((score[j] - peak) * 1.4426950408889634).exp2(), F(0.0))
        denom = denom + e
        score[j] = (row >= 0).select(e * kv_scale(d, d.vs, fx.max(row, I32(0))), F(0.0))
    denom = reduce_wave(denom)
    if lane == 0:
        red[t // 64] = denom
    fx.gpu.barrier()
    denom = reduce_wave(red[lane % 16], 16)
    col = t % 32 * 8
    v = [F(0.0) for _ in range(8)]
    # 32 groups of 32 lanes gather eight values. Avoid FMA contraction here
    # since multiplying by an FP32 probability can introduce rounding.
    limit = count // 256 * 256
    for off in fx.range(t // 32, limit, 256):
        slots = [rows_local[off + m * 32] for m in range(8)]
        vs = [read_value(d, fx.max(I32(0), slots[m]) * 256 + col) for m in range(8)]
        probs = [score[off + m * 32] for m in range(8)]
        for m in fx.range_constexpr(8):
            vv = value_values(d, vs[m])
            v = [
                v[i] + (slots[m] >= 0).select(vv[i], F(0.0)) * probs[m]
                for i in range(8)
            ]
    for j in fx.range(limit + t // 32, count, 32):
        row = rows_local[j]
        vals = read_value(d, fx.max(I32(0), row) * 256 + col)
        vv = value_values(d, vals)
        w = score[j]
        v = [v[i] + (row >= 0).select(vv[i], F(0.0)) * w for i in range(8)]
    for i in fx.range_constexpr(8):
        y = v[i] + v[i].shuffle_xor(32, 64)
        if lane < 32:
            partial[t // 64 * 256 + col + i] = y
    fx.gpu.barrier()
    if t < 256:
        total = F(0.0)
        for i in fx.range_constexpr(16):
            total = total + partial[i * 256 + t]
        off = h * 256 + t
        norm = (denom > 0.0).select(bf(total / fx.max(denom, F(1.0e-20))), F(0.0))
        s.core[r * 4096 + off] = B(norm * bf(sig(F(s.proj[r * 12288 + off]))))


def needs_ranking(d):
    return (
        (length(d, 0) >= 2052)
        | (length(d, 1) >= 2052)
        | (length(d, 2) >= 2052)
        | (length(d, 3) >= 2052)
    )


@trace
def rank_groups(a, d):
    if needs_ranking(d):
        if d.width > SHORT_PAGES:
            long_scores(a, d)
        else:
            scores(a, d)


@trace
def merge_groups(a, d):
    if d.width > SHORT_PAGES:
        if length(d, a.b // 4) >= 2052:
            merge_candidates(a)


@trace
def sparse(a, d):
    grid()
    update(a, d)
    grid()
    pool(a, d)
    grid()
    if needs_ranking(d):
        if d.width > SHORT_PAGES:
            long_scores(a, d)
            grid()
            merge_candidates(a)
        else:
            scores(a, d)
    grid()
    select_rows(a, d)
    grid()
    attend(a, d)
    grid()


@trace
def copy_rows(a, src, dst, active, pad):
    row = a.b // 16
    i = a.b % 16 * 512 + a.t
    if a.t < 512:
        if fx.const_expr(pad):
            dst[row * 8192 + i] = src[fx.min(row, active - 1) * 8192 + i]
        else:
            if row < active:
                dst[row * 8192 + i] = src[row * 8192 + i]


@trace
def draft_projection(a, w, scales, residual):
    # The draft output matrix uses W8A8 with one scale per channel.
    b, t, s = a.b, a.t, a.s
    if b < 4:
        peak = F(0.0)
        for j in fx.range_constexpr(4):
            peak = fx.max(peak, fx.math.absf(F(s.core[b * 4096 + j * 1024 + t])))
        peak = block_reduce(a, peak, True)
        scale = (peak > 0.0).select(peak / 127.0, F(1.0))
        if t == 0:
            s.xs[b] = scale
        for j in fx.range_constexpr(4):
            off = b * 4096 + j * 1024 + t
            s.mq[off] = quant(F(s.core[off]), scale)
    grid()
    for j in fx.range(8, unroll=1):
        i = a.wave + j * 1024
        c, r = i % 2048, i // 2048
        y = dot(s.mq + r * 4096, w + c * 4096, a.lane, 4096)
        if a.lane == 0:
            inject(s, residual, s.h1, i, F(y) * scales[c] * s.xs[r])
    grid()


@trace
def tasks(block, count, width, invoke, parallel):
    # Every wave of a CTA receives the same task. Only 64-wide stages
    # may contain grid barriers: all CTAs then take exactly count turns.
    for task in fx.range(block, count * width, 64, unroll=1):
        if fx.const_expr(parallel and width == 64):
            turn = task // 64
            # Rotate four groups of 16 CTAs across the QSA requests.
            request = turn + block // 16
            request = (request >= count).select(request - count, request)
            request = (request >= count).select(request - count, request)
            invoke(request, block)
        elif fx.const_expr(parallel):
            # Interleave requests in every round, including the 11-block
            # HC down projection. Only B=2,3,4 reaches this specialization.
            local = (count == 4).select(
                task // 4, (count == 3).select(task // 3, task // 2)
            )
            invoke(task - local * count, local)
        else:
            invoke(task // width, task % width)
        fx.gpu.barrier()


def layer_body(args, lds, t, b, qsa, batched, draft):
    norm0, down0, up0, projection, pscale, p0, x, scratch = args[:8]
    norm1, down1, up1, output, router, gu, gs, down, ds, out = args[8:18]
    state = [p0, *args[18:]]
    rows_total = I32(args[43]) if batched else I32(4)
    stride = I32(args[44]) if batched else I32(0)
    active = fx.min(rows_total, I32(4))
    # Each request owns one global scratch tile. Later draft steps share a
    # single tile with one active row per request and independent page tables.
    size = QSA_BYTES + 8 * CANDIDATE_KEYS if qsa else 429040

    parallel = batched and not draft
    count = (rows_total + 3) // 4
    root = SimpleNamespace(t=t, b=b, lane=t % 64, wave=b * 16 + t // 64, lds=lds)

    def stage(width, fn):
        def invoke(tile, block):
            a = SimpleNamespace(
                t=t,
                b=block,
                lane=t % 64,
                wave=block * 16 + t // 64,
                lds=lds,
                s=fields(scratch + I64(tile) * size),
                tile=tile,
            )
            fn(a)

        if batched:
            tasks(b, count, width, invoke, parallel)
        else:
            invoke(I32(0), b)

    def source(a):
        return a.s.cv if draft else ptr(x) + a.tile * 32768

    def dest(a):
        return a.s.cv if draft else ptr(out) + a.tile * 32768

    def hc(h, norm, down_w, up_w, aux, name, n):
        stage(16, lambda a: hc_norm(a, h(a), ptr(norm)))
        grid()
        panels = 3 if parallel else 1
        stage(33 // panels, lambda a: hc_down(a, ptr(down_w), panels))
        grid()
        if parallel:
            batch_hc_up(root, ptr(up_w), scratch, size, count)
        else:
            stage(32, lambda a: hc_up(a, ptr(up_w)))
        grid()
        stage(
            4 + (n + 15) // 16, lambda a: hc_quant(a, ptr(aux), getattr(a.s, name), n)
        )
        grid()

    def attention(a):
        tile = a.tile
        if qsa:
            sparse(a, qargs(state, tile, active, stride, draft))
            return
        delta(
            a,
            ptr(state[1]),
            ptr(state[2]),
            ptr(state[3]),
            ptr(state[4]),
            ptr(state[5]),
            ptr(state[6], F),
            ptr(state[7]),
            ptr(state[8]),
            ptr(state[9], F),
            ptr(state[10], I32) + tile,
            ptr(state[11], I32) + tile,
            ptr(state[12], I32),
            state[13],
            parallel,
        )

    if draft:
        stage(64, lambda a: copy_rows(a, ptr(x) + a.tile * 32768, a.s.cv, active, True))
        grid()
    hc(source, norm0, down0, up0, p0, "index" if qsa else "ba", 640 if qsa else 64)
    projection_args = (ptr(projection, fx.Int8), ptr(pscale, F), 9216 if qsa else 12288)
    if parallel:
        batch_project(root, *projection_args, scratch, size, count)
        grid()
        if qsa:

            def metadata(a):
                return qargs(state, a.tile, active, stride, False)

            stage(5, lambda a: update(a, metadata(a)))
            grid()
            stage(1, lambda a: pool(a, metadata(a)))
            grid()
            stage(64, lambda a: rank_groups(a, metadata(a)))
            grid()
            stage(16, lambda a: merge_groups(a, metadata(a)))
            grid()
            stage(4, lambda a: select_rows(a, metadata(a)))
            grid()
            stage(64, lambda a: attend(a, metadata(a)))
        else:

            def replay(a):
                return (
                    ptr(state[10], I32) + a.tile,
                    ptr(state[11], I32) + a.tile,
                    ptr(state[12], I32),
                    state[13],
                )

            stage(
                8,
                lambda a: batch_convolution(
                    a, ptr(state[1]), ptr(state[5]), *replay(a)
                ),
            )
            grid()
            stage(32, attention)
            grid()
            stage(
                8, lambda a: delta_norm(a, ptr(state[4]), replay_address(*replay(a))[2])
            )
        grid()
    else:
        stage(64, lambda a: project(a, *projection_args))
        stage(64, attention)
    if draft:
        stage(
            64,
            lambda a: draft_projection(
                a, ptr(output, fx.Int8), ptr(state[12], F), source(a)
            ),
        )
    elif parallel:
        batch_output(root, ptr(output), ptr(x), scratch, size, count)
        grid()
    else:
        stage(64, lambda a: output_projection(a, ptr(output), source(a)))
    hc(lambda a: a.s.h1, norm1, down1, up1, router, "logits", 257)
    stage(4, route)
    grid()
    if parallel:
        expert_table(root, scratch, size, count)
        grouped_up(root, ptr(gu, fx.Int8), ptr(gs, F), scratch, size, count)
    else:
        stage(63, lambda a: expert_up(a, ptr(gu, fx.Int8), ptr(gs, F)))
    grid()
    stage(36, expert_quant)
    grid()
    if parallel:
        grouped_down(root, ptr(down, fx.Int8), ptr(ds, F), scratch, size, count)
        grid()
        stage(8, lambda a: combine(a, dest(a)))
    else:
        stage(64, lambda a: expert_down(a, ptr(down, fx.Int8), ptr(ds, F), dest(a)))
    if draft:
        grid()
        stage(
            64,
            lambda a: copy_rows(a, dest(a), ptr(out) + a.tile * 32768, active, False),
        )


def generate(qsa, batched=False, draft=False):
    """Trace a specialization and return its cached or freshly built ELF."""
    from atom.mono.runtime.code_objects import launcher_code_objects

    start = perf_counter()
    # The HC down projection stages 4 x 8192 BF16 values. After the
    # last MMAC, a CTA barrier releases this storage for FP32 partials.
    lds_size = 16384
    name = "mono64_qsa_packed" if qsa else "mono64_gdn_packed"

    if draft:
        name = "mono64_draft_packed"
    elif batched:
        name = name.replace("_packed", "_batch_packed")
    argc = 45 if batched else 43

    @fc.kernel(name=name, known_block_size=[1024, 1, 1])
    def layer(args):
        t, b = fx.thread_idx.x, fx.block_idx.x
        lds = fx.SharedAllocator().allocate(fx.Array[F, lds_size, 16]).peek().ptr
        layer_body(args, lds, t, b, qsa, batched, draft)

    # Trace only. Each argument must lower to one 64-bit
    # kernarg. The host binds actual values at cooperative launch time.
    @fc.jit
    def trace_layer(word: fx.Int64, stream: fx.Stream = fx.Stream(None)):
        layer([word] * argc).launch(grid=(64, 1, 1), block=(1024, 1, 1), stream=stream)

    fc.compile(trace_layer, 0, compile_only=True)
    elf = launcher_code_objects(trace_layer)
    if len(elf) != 1 or name.encode() not in elf[0] or b"gfx938" not in elf[0]:
        raise RuntimeError("expected one gfx938 code object for " + name)
    info = trace_layer.cache_info()
    logging.getLogger("atom").info(
        "Mono64 FlyDSL JIT %s cache=%s elapsed=%.2fs",
        name,
        "disabled" if info is None else "hit" if info.hits else "miss",
        perf_counter() - start,
    )
    return elf[0]


if __name__ == "__main__":
    from pathlib import Path
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("kind", choices=["gdn", "qsa"])
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    (args.directory / (args.kind + ".co")).write_bytes(generate(args.kind == "qsa"))
