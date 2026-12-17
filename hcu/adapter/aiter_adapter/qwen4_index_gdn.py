# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""gfx938 single-request Qwen4 index scoring and GDN preparation."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gdn_qk(Q, K, Qn, Kn, T, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    off = row[:, None] * 128 + tl.arange(0, 128)[None, :]
    mask = row[:, None] < T * 16
    q = tl.load(Q + off, mask, 0.0).to(tl.float32)
    k = tl.load(K + off, mask, 0.0).to(tl.float32)
    tl.store(Qn + off, q * tl.rsqrt(tl.sum(q * q, 1) + 1.0e-6)[:, None], mask)
    tl.store(Kn + off, k * tl.rsqrt(tl.sum(k * k, 1) + 1.0e-6)[:, None], mask)


@triton.jit
def _gdn_gate_kkt(
    K, Log, A, B, Bias, Beta, G, Mat, T, sa, sb, PAIR: tl.constexpr, Q=None, S=None
):
    t = tl.arange(0, 64)
    i = t + tl.program_id(0) * 64
    head = tl.program_id(1) * PAIR
    k = tl.load(
        K + (i[:, None] * 16 + head // 2) * 128 + tl.arange(0, 128)[None, :],
        i[:, None] < T,
        0.0,
    )
    # Each pair of value heads shares one K head. Keep the FP32 KKT dot
    # and BF16 beta rounding of the chunk solver.
    kf = k.to(tl.float32)
    dot = tl.dot(kf, tl.trans(kf))
    # The same K tile and prefix differences form the causal QK
    # coefficients for the output. Share this dot across paired heads.
    if S is not None:
        q = tl.load(
            Q + (i[:, None] * 16 + head // 2) * 128 + tl.arange(0, 128)[None, :],
            i[:, None] < T,
            0.0,
        )
        score = tl.dot(q, tl.trans(k))
    for r in tl.static_range(PAIR):
        h = head + r
        x = tl.load(A + i * sa + h, i < T, 0.0).to(tl.float32) + tl.load(Bias + h).to(
            tl.float32
        )
        g = -tl.exp(tl.load(Log + h).to(tl.float32)) * tl.where(
            x <= 20.0, tl.log(1.0 + tl.exp(x)), x
        )
        b = tl.load(B + i * sb + h, i < T, 0.0).to(tl.float32)
        beta = tl.sigmoid(b).to(tl.bfloat16)
        prefix = tl.cumsum(tl.where(i < T, g, 0.0), axis=0)
        tl.store(G + i * 32 + h, prefix, i < T)
        tl.store(Beta + i * 32 + h, beta, i < T)
        delta = prefix[:, None] - prefix[None, :]
        if S is not None:
            z = score * tl.exp(delta)
            off = ((tl.program_id(0) * 32 + h) * 64 + t[:, None]) * 64 + t[None, :]
            tl.store(
                S + off, tl.where((t[:, None] >= t[None, :]) & (i[:, None] < T), z, 0.0)
            )
        mat = (
            dot
            * tl.exp(tl.where(delta <= 0.0, delta, -float("inf")))
            * beta.to(tl.float32)[:, None]
        )
        tl.store(
            Mat + (i[:, None] * 32 + h) * 64 + t[None, :],
            tl.where(t[:, None] > t[None, :], mat, 0.0),
            i[:, None] < T,
        )


def gdn_prepare(q, k, log, a, b, bias, *, with_scores=False):
    """Normalize Q/K and form inclusive decay, beta and lower KKT blocks.

    Single sequence with 16 key heads, two value heads per key, and
    64-row WY chunks. When requested, append BF16 causal QK tiles. Return None when the original solver is needed.
    """
    if q.ndim != 4:
        return None
    t = q.shape[1]
    if not (
        64 <= t <= 8192
        and q.is_cuda
        and q.shape == k.shape == (1, t, 16, 128)
        and q.dtype == k.dtype == a.dtype == b.dtype == torch.bfloat16
        and q.is_contiguous()
        and k.is_contiguous()
        and log.numel() == bias.numel() == 32
        and log.is_contiguous()
        and bias.is_contiguous()
        and all(x.dtype in (torch.bfloat16, torch.float32) for x in (log, bias))
        and a.shape == b.shape == (t, 32)
        and a.stride(1) == b.stride(1) == 1
        and all(x.device == q.device for x in (k, log, a, b, bias))
    ):
        return None
    with torch.cuda.device(q.device):
        qn, kn = torch.empty_like(q), torch.empty_like(k)
        _gdn_qk[(t,)](q, k, qn, kn, t, 16, num_warps=2)
        beta = a.new_empty((1, t, 32))
        g = a.new_empty(beta.shape, dtype=torch.float32)
        mat = g.new_empty((1, t, 32, 64))
        # Short sequences need more independent blocks to fill the CUs.
        pair = 2 if t >= 256 else 1
        scores = q.new_empty((triton.cdiv(t, 64), 32, 64, 64)) if with_scores else None
        _gdn_gate_kkt[(triton.cdiv(t, 64), 32 // pair)](
            kn,
            log,
            a,
            b,
            bias,
            beta,
            g,
            mat,
            t,
            a.stride(0),
            b.stride(0),
            pair,
            qn if with_scores else None,
            scores,
            num_warps=4,
            num_stages=1,
        )
    if with_scores:
        return qn, kn, g, beta, mat, scores
    return qn, kn, g, beta, mat


@triton.jit
def _mqa_gfx938(
    Q,
    K,
    Table,
    Req,
    Pos,
    Ctx,
    Out,
    Visible,
    Starts,
    N,
    Cols,
    Pages,
    StrideQ,
    StrideH,
    StrideP,
    StrideK,
    Div,
    PAGE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STACK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    col0 = tl.program_id(1) * BN
    cols = col0 + tl.arange(0, BN)
    valid = rows < N
    req = tl.load(Req + rows, valid, -1)
    pos = tl.load(Pos + rows, valid, -1)
    limit = tl.load(Ctx)
    count = tl.where(req == 0, tl.maximum(0, tl.minimum((pos + 1) // 4, limit // 4)), 0)
    if col0 == 0:
        tl.store(Visible + rows, count, valid)
        if Starts is not None:
            tl.store(Starts + rows, 0, valid)
    if col0 >= tl.max(count, 0):
        return
    page = tl.load(Table + cols // PAGE, cols < Cols, -1)
    ok = (page >= 0) & (page < Pages)
    d = tl.arange(0, 128)
    addr = page.to(tl.int64) * StrideP + (cols % PAGE) * StrideK
    kt = tl.load(K + addr[None, :] + d[:, None], ok[None, :], 0.0)
    # Match both reduction orders used by the ATOM scorer so a near
    # tie cannot silently change the selected key groups.
    if STACK:
        h = tl.arange(0, BM * 4)
        r = tl.program_id(0) * BM + h // 4
        q = tl.load(
            Q + r[:, None] * StrideQ + (h % 4)[:, None] * StrideH + d[None, :],
            r[:, None] < N,
            0.0,
        )
        dots = tl.maximum(tl.dot(q, kt), 0.0)
        score = tl.sum(tl.reshape(dots, (BM, 4, BN)), 1)
    else:
        score = tl.full((BM, BN), 0.0, tl.float32)
        for j in tl.static_range(4):
            q = tl.load(
                Q + rows[:, None] * StrideQ + j * StrideH + d[None, :],
                valid[:, None],
                0.0,
            )
            score += tl.maximum(tl.dot(q, kt), 0.0)
    val = tl.where(cols[None, :] < count[:, None], score / Div, -float("inf"))
    tl.store(
        Out + rows[:, None] * Cols + cols[None, :],
        val,
        valid[:, None] & (cols[None, :] < Cols),
    )


def mqa_logits(
    q, k, table, req, pos, ctx, ratio=4, divisor=None, max_columns=None, starts=None
):
    """Score one request against its BF16 compressed index cache.

    Only the visible prefix of each row is consumed by top-k. Like the
    generic scorer, whole tiles beyond every causal horizon are unwritten.
    """
    n = q.size(0)
    if not (
        q.is_cuda
        and 64 <= n <= 8192
        and q.shape == (n, 4, 128)
        and k.ndim == 4
        and k.shape[2:] == (1, 128)
        and k.size(1) in (4, 16)
        and q.dtype == k.dtype == torch.bfloat16
        and q.stride(-1) == k.stride(-1) == 1
        and table.ndim == 2
        and table.size(0) == 1
        and table.stride(1) == 1
        and table.dtype in (torch.int32, torch.int64)
        and ratio == 4
        and req.shape == pos.shape == (n,)
        and ctx.shape == (1,)
        and all(
            x.is_contiguous() and x.dtype in (torch.int32, torch.int64)
            for x in (req, pos, ctx)
        )
        and (
            starts is None
            or (
                starts.shape == (n,)
                and starts.is_contiguous()
                and starts.device == q.device
                and starts.dtype in (torch.int32, torch.int64)
            )
        )
        and all(x.device == q.device for x in (k, table, req, pos, ctx))
    ):
        return None
    cols = table.size(1) * k.size(1)
    if max_columns is not None:
        cols = max(1, min(cols, int(max_columns)))
    if (
        not table.size(1)
        or not 0 < cols <= 2048
        or (divisor is not None and divisor <= 0)
    ):
        return None
    if n <= 256:
        bm, bn, nw = 8, 64, 2
    elif cols <= 128:
        bm, bn, nw = 16, 64, 2
    else:
        bm, bn, nw = (16 if cols <= 512 else 32), 128, 4
    with torch.cuda.device(q.device):
        out = q.new_empty((n, cols), dtype=torch.float32)
        visible = q.new_empty(n, dtype=torch.int32)
        _mqa_gfx938[(triton.cdiv(n, bm), triton.cdiv(cols, bn))](
            q,
            k,
            table,
            req,
            pos,
            ctx,
            out,
            visible,
            starts,
            n,
            cols,
            k.size(0),
            *q.stride()[:2],
            *k.stride()[:2],
            128**0.5 if divisor is None else float(divisor),
            k.size(1),
            bm,
            bn,
            n <= 256,
            num_warps=nw,
            num_stages=1,
        )
    return out, visible
