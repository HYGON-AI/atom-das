# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""gfx938 prefill primitives for the TP1 W8A8 Qwen4 dimensions."""

from functools import lru_cache
import inspect

import torch
import triton
import triton.language as tl

from .qwen4_index_gdn import gdn_prepare as gdn_prepare, mqa_logits as mqa_logits


@triton.jit
def _qsa_fp8_prefill(
    Q,
    K,
    V,
    KS,
    VS,
    Ids,
    Pages,
    Req,
    Out,
    scale,
    qrow,
    kpage,
    krow,
    spage,
    srow,
    istride,
    tstride,
    nreq,
    npages,
    width,
    cols,
    PAGE: tl.constexpr,
    BN: tl.constexpr,
):
    token = tl.program_id(0)
    group = tl.program_id(1)
    d = tl.arange(0, 256)
    h = tl.arange(0, 16)
    heads = group * 8 + h
    req = tl.load(Req + token)
    good = (req >= 0) & (req < nreq)
    q = tl.load(
        Q + token * qrow + heads[:, None] * 256 + d[None, :], h[:, None] < 8, 0.0
    )
    q = (q * scale * 1.4426950408889634).to(tl.bfloat16)
    maximum = tl.full((16,), -1.0e20, tl.float32)
    mass = tl.full((16,), 0.0, tl.float32)
    result = tl.full((16, 256), 0.0, tl.float32)
    for start in tl.range(0, width, BN):
        j = start + tl.arange(0, BN)
        idx = tl.load(Ids + token * istride + j, j < width, -1)
        valid = good & (idx >= 0) & (idx // PAGE < cols)
        p = tl.load(Pages + req.to(tl.int64) * tstride + idx // PAGE, valid, -1)
        valid = valid & (p >= 0) & (p < npages)
        # Empty tiles can occur anywhere, including after an invalid page.
        if tl.max(valid.to(tl.int32), 0) > 0:
            off = p.to(tl.int64) * kpage + (idx % PAGE) * krow + group * 256
            so = p.to(tl.int64) * spage + (idx % PAGE) * srow + group
            a = tl.load(KS + so, valid, 0.0)
            b = tl.load(VS + so, valid, 0.0)
            k = tl.load(K + off[:, None] + d[None, :], valid[:, None], 0.0)
            v = tl.load(V + off[:, None] + d[None, :], valid[:, None], 0.0)
            dot = tl.dot(q, tl.trans(k.to(tl.bfloat16)))
            logits = tl.where(valid[None, :], dot * a[None, :], -1.0e20)
            m = tl.maximum(maximum, tl.max(logits, 1))
            r = tl.exp2(maximum - m)
            w = tl.where(valid[None, :], tl.exp2(logits - m[:, None]), 0.0)
            result = tl.dot(
                (w * b[None, :]).to(tl.bfloat16),
                v.to(tl.bfloat16),
                acc=result * r[:, None],
            )
            mass = mass * r + tl.sum(w, 1)
            maximum = m
    y = result / tl.maximum(mass[:, None], 1.0e-20)
    tl.store(Out + token * 4096 + heads[:, None] * 256 + d[None, :], y, h[:, None] < 8)


def qsa_fp8_prefill(q, k, v, indices, pages, requests, scale, k_scale, v_scale):
    """Return None for other layouts. Page entries and indices may be -1.

    Consume ATOM's logical selection directly, without expanding K/V.
    Keep 32-column online softmax tiles and BF16 probability rounding.
    """
    tokens = q.size(0)
    if not (
        q.is_cuda
        and q.shape == (tokens, 16, 256)
        and q.dtype == torch.bfloat16
        and q.stride()[1:] == (256, 1)
        and 16 <= tokens <= 8192
        and k.ndim == 4
        and k.size(1) > 0
        and k.shape[2:] == (2, 256)
        and k.stride()[2:] == (256, 1)
        and k.shape == v.shape
        and k.stride() == v.stride()
        and k.dtype == v.dtype == torch.float8_e4m3fn
        and k_scale is not None
        and v_scale is not None
        and k_scale.dtype == v_scale.dtype == torch.float32
        and k_scale.shape == v_scale.shape == k.shape[:3]
        and k_scale.stride(2) == 1
        and k_scale.stride() == v_scale.stride()
        and indices.ndim == 2
        and indices.size(0) == tokens
        and indices.stride(1) == 1
        and indices.dtype == torch.int32
        and 0 < indices.size(1) <= 4096
        # For short query batches and wide selections keep ATOM's split-K
        # parallelism and the original reduction order.
        and (tokens >= 128 or indices.size(1) < 512)
        and pages.ndim == 2
        and pages.stride(1) == 1
        and pages.dtype in (torch.int32, torch.int64)
        and requests.shape == (tokens,)
        and requests.is_contiguous()
        and requests.dtype in (torch.int32, torch.int64)
        and all(
            x.device == q.device
            for x in (k, v, indices, pages, requests, k_scale, v_scale)
        )
    ):
        return None
    with torch.cuda.device(q.device):
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        _qsa_fp8_prefill[(tokens, 2)](
            q,
            k,
            v,
            k_scale,
            v_scale,
            indices,
            pages,
            requests,
            out,
            scale,
            q.stride(0),
            *k.stride()[:2],
            *k_scale.stride()[:2],
            indices.stride(0),
            pages.stride(0),
            pages.size(0),
            k.size(0),
            indices.size(1),
            pages.size(1),
            k.size(1),
            32,
            num_warps=2,
            num_stages=1,
        )
    return out


@triton.jit
def _gdn_paged(
    K,
    W,
    U,
    G,
    State,
    Src,
    Dst,
    Reset,
    H,
    Y,
    T,
    slots,
    stride,
    BV: tl.constexpr,
    Q=None,
    S=None,
    O=None,
):
    block = tl.program_id(0)
    head = tl.program_id(1)
    src = tl.load(Src).to(tl.int64)
    dst = tl.load(Dst).to(tl.int64)
    reset = tl.load(Reset)
    active = (src >= 0) & (src < slots) & (reset == 0)
    d = tl.arange(0, 64)
    c = block * BV + tl.arange(0, BV)
    off = head * 16384 + d[:, None] * 128 + c[None, :]
    # Each CTA owns a disjoint group of value columns. The source and
    # destination may be the same slot for this single sequence.
    s0 = tl.load(State + src * stride + off, active, 0.0).to(tl.float32)
    s1 = tl.load(State + src * stride + off + 8192, active, 0.0).to(tl.float32)
    for chunk in range(tl.cdiv(T, 64)):
        row = chunk * 64 + d
        if O is None:
            # Publish the state before each chunk for the output projection.
            store = H + chunk * 32 * 16384 + off
            tl.store(store, s0)
            tl.store(store + 8192, s1)
        wo = (row[:, None] * 32 + head) * 128 + d[None, :]
        a = tl.load(W + wo, row[:, None] < T, 0.0)
        b = tl.load(W + wo + 64, row[:, None] < T, 0.0)
        vo = (row[:, None] * 32 + head) * 128 + c[None, :]
        u = tl.load(U + vo, row[:, None] < T, 0.0)
        pred = tl.dot(a, s0.to(tl.bfloat16)) + tl.dot(b, s1.to(tl.bfloat16))
        delta = u - pred
        if O is None:
            tl.store(Y + vo, delta, row[:, None] < T)
        g = tl.load(G + row * 32 + head, row < T, 0.0)
        end = tl.load(G + (tl.minimum(T, chunk * 64 + 64) - 1) * 32 + head)
        decay = tl.exp(end)
        update = (delta * tl.where(row < T, tl.exp(end - g), 0.0)[:, None]).to(
            tl.bfloat16
        )
        ko = (row[:, None] * 16 + head // 2) * 128 + d[None, :]
        k0 = tl.load(K + ko, row[:, None] < T, 0.0)
        k1 = tl.load(K + ko + 64, row[:, None] < T, 0.0)
        if O is not None:
            # Project the entering state before advancing it. Keep the
            # same BF16 rounding as storing H and delta and reloading them.
            q0 = tl.load(Q + ko, row[:, None] < T, 0.0)
            q1 = tl.load(Q + ko + 64, row[:, None] < T, 0.0)
            value = tl.dot(q0, s0.to(tl.bfloat16)) + tl.dot(q1, s1.to(tl.bfloat16))
            z = tl.load(S + ((chunk * 32 + head) * 64 + d[:, None]) * 64 + d[None, :])
            scale: tl.constexpr = 128**-0.5
            out = (
                value * tl.exp(g)[:, None] * scale
                + tl.dot(z, delta.to(tl.bfloat16)) * scale
            )
            tl.store(O + vo, out, row[:, None] < T)
        s0 = s0 * decay + tl.dot(tl.trans(k0), update)
        s1 = s1 * decay + tl.dot(tl.trans(k1), update)
    write = (dst >= 0) & (dst < slots)
    tl.store(State + dst * stride + off, s0, write)
    tl.store(State + dst * stride + off + 8192, s1, write)


def supports_state(state, src, dst, reset):
    return (
        state.is_cuda
        and state.ndim == 4
        and state.shape[1:] == (32, 128, 128)
        and state.dtype in (torch.float32, torch.bfloat16)
        and state.stride()[1:] == (16384, 128, 1)
        and state.stride(0) >= 524288
        and all(
            x is not None and x.numel() == 1 and x.device == state.device
            for x in (src, dst, reset)
        )
        and src.dtype in (torch.int32, torch.int64)
        and dst.dtype in (torch.int32, torch.int64)
        and reset.dtype == torch.bool
    )


def gdn_paged_state(k, w, u, g, state, src, dst, reset):
    """Run one sequence of 64-token WY chunks. Update the destination slot.

    K is normalized, W/U are the chunk coefficients and G is the inclusive
    log decay within each chunk. State layout is [slot,head,key,value].
    Invalid reads behave as resets and invalid writes are discarded.
    """
    t = k.size(1)
    if not supports_state(state, src, dst, reset) or t < 1:
        raise ValueError("expected a single sequence and a paged GDN state")
    for x, shape, dtype in (
        (k, (1, t, 16, 128), torch.bfloat16),
        (w, (1, t, 32, 128), torch.bfloat16),
        (u, (1, t, 32, 128), torch.bfloat16),
        (g, (1, t, 32), torch.float32),
    ):
        if (
            x.shape != shape
            or x.dtype != dtype
            or not x.is_contiguous()
            or x.device != state.device
        ):
            raise ValueError(f"expected contiguous {shape} {dtype} on the state device")
    with torch.cuda.device(k.device):
        h = k.new_empty((1, triton.cdiv(t, 64), 32, 128, 128))
        y = torch.empty_like(u)
        _gdn_paged[(4, 32)](
            k,
            w,
            u,
            g,
            state,
            src,
            dst,
            reset,
            h,
            y,
            t,
            state.size(0),
            state.stride(0),
            32,
            num_warps=2,
            num_stages=1,
        )
    return h, y


@triton.jit
def _wy_dot(x, y):
    return tl.dot(x, y, input_precision="ieee")


@triton.jit
def _wy_rhs(K, V, B, G, row, h, c, T, W: tl.constexpr):
    beta = tl.load(B + row * 32 + h, row < T, 0.0).to(tl.float32)
    if W:
        x = tl.load(
            K + (row[:, None] * 16 + h // 2) * 128 + c[None, :], row[:, None] < T, 0.0
        ).to(tl.float32)
        return (
            x * beta[:, None] * tl.exp(tl.load(G + row * 32 + h, row < T, 0.0))[:, None]
        )
    else:
        x = tl.load(
            V + (row[:, None] * 32 + h) * 128 + c[None, :], row[:, None] < T, 0.0
        ).to(tl.float32)
        return x * beta[:, None]


@triton.jit
def _gdn_wy(K, V, B, G, A, I, W, U, T, BC: tl.constexpr):
    # A is [T,32,64], I stores four inverse diagonal tiles in
    # [T,32,16]. Build the six off-diagonal tiles in registers, then
    # apply them to both right-hand sides in the original FP32 order.
    h = tl.program_id(1)
    t = tl.program_id(0) * 64 + tl.arange(0, 16)
    c = tl.program_id(2) * BC + tl.arange(0, BC)
    j = tl.arange(0, 16)
    r = t[:, None] * 32 + h
    i = I + r * 16 + j[None, :]
    a = A + r * 64 + j[None, :]
    d0 = tl.load(i, t[:, None] < T, 0.0)
    d1 = tl.load(i + 16 * 32 * 16, t[:, None] + 16 < T, 0.0)
    d2 = tl.load(i + 2 * 16 * 32 * 16, t[:, None] + 32 < T, 0.0)
    d3 = tl.load(i + 3 * 16 * 32 * 16, t[:, None] + 48 < T, 0.0)
    a10 = tl.load(a + 16 * 32 * 64, t[:, None] + 16 < T, 0.0)
    a20 = tl.load(a + 2 * 16 * 32 * 64, t[:, None] + 32 < T, 0.0)
    a21 = tl.load(a + 2 * 16 * 32 * 64 + 16, t[:, None] + 32 < T, 0.0)
    a30 = tl.load(a + 3 * 16 * 32 * 64, t[:, None] + 48 < T, 0.0)
    a31 = tl.load(a + 3 * 16 * 32 * 64 + 16, t[:, None] + 48 < T, 0.0)
    a32 = tl.load(a + 3 * 16 * 32 * 64 + 32, t[:, None] + 48 < T, 0.0)
    b10 = -_wy_dot(_wy_dot(d1, a10), d0)
    b21 = -_wy_dot(_wy_dot(d2, a21), d1)
    b32 = -_wy_dot(_wy_dot(d3, a32), d2)
    b20 = -_wy_dot(d2, _wy_dot(a20, d0) + _wy_dot(a21, b10))
    b31 = -_wy_dot(d3, _wy_dot(a31, d1) + _wy_dot(a32, b21))
    b30 = -_wy_dot(d3, _wy_dot(a30, d0) + _wy_dot(a31, b10) + _wy_dot(a32, b20))
    for side in tl.static_range(2):
        x0 = _wy_rhs(K, V, B, G, t, h, c, T, side == 0)
        x1 = _wy_rhs(K, V, B, G, t + 16, h, c, T, side == 0)
        x2 = _wy_rhs(K, V, B, G, t + 32, h, c, T, side == 0)
        x3 = _wy_rhs(K, V, B, G, t + 48, h, c, T, side == 0)
        o = W if side == 0 else U
        p = o + r * 128 + c[None, :]
        tl.store(p, _wy_dot(d0, x0), t[:, None] < T)
        tl.store(
            p + 16 * 32 * 128, _wy_dot(b10, x0) + _wy_dot(d1, x1), t[:, None] + 16 < T
        )
        tl.store(
            p + 2 * 16 * 32 * 128,
            _wy_dot(b20, x0) + _wy_dot(b21, x1) + _wy_dot(d2, x2),
            t[:, None] + 32 < T,
        )
        tl.store(
            p + 3 * 16 * 32 * 128,
            _wy_dot(b30, x0) + _wy_dot(b31, x1) + _wy_dot(b32, x2) + _wy_dot(d3, x3),
            t[:, None] + 48 < T,
        )


def gdn_wy_output(q, k, v, g, beta, mat, inverse, scores, state, src, dst, reset, out):
    """Apply WY blocks, update one state slot and write the BF16 output."""
    t = k.size(1)
    chunks = triton.cdiv(t, 64)
    if not 64 <= t <= 512 or not supports_state(state, src, dst, reset):
        raise ValueError("expected one 64-512 token GDN request")
    for x, shape, dtype in (
        (q, (1, t, 16, 128), torch.bfloat16),
        (k, (1, t, 16, 128), torch.bfloat16),
        (v, (1, t, 32, 128), torch.bfloat16),
        (out, (1, t, 32, 128), torch.bfloat16),
        (g, (1, t, 32), torch.float32),
        (beta, (1, t, 32), torch.bfloat16),
        (mat, (1, t, 32, 64), torch.float32),
        (inverse, (1, t, 32, 16), torch.float32),
        (scores, (chunks, 32, 64, 64), torch.bfloat16),
    ):
        if (
            x.shape != shape
            or x.dtype != dtype
            or not x.is_contiguous()
            or x.device != state.device
        ):
            raise ValueError(f"expected contiguous {shape} {dtype} on the state device")
    with torch.cuda.device(k.device):
        w, u = torch.empty_like(v), torch.empty_like(v)
        _gdn_wy[(chunks, 32, 1)](
            k,
            v,
            beta,
            g,
            mat,
            inverse,
            w,
            u,
            t,
            128,
            num_warps=2 if t >= 256 else 4,
            num_stages=1,
        )
        _gdn_paged[(4, 32)](
            k,
            w,
            u,
            g,
            state,
            src,
            dst,
            reset,
            None,
            None,
            t,
            state.size(0),
            state.stride(0),
            32,
            q,
            scores,
            out,
            num_warps=8,
            num_stages=1,
        )
    return out


@lru_cache(maxsize=1)
def _boltops():
    try:
        from importlib import import_module

        mod = import_module("boltops.fused_moe.triton.fused_moe")
        if not all(
            callable(getattr(mod, name, None))
            for name in ("moe_sorting_ck", "per_token_quant_triton", "triton_moe_sum")
        ):
            return None
        if (
            "row_multiplier"
            not in inspect.signature(mod.triton_activation_quant).parameters
        ):
            return None
        if "ck_topk" not in inspect.signature(mod.invoke_fused_moe_kernel).parameters:
            return None
    except (AttributeError, ImportError, TypeError, ValueError):
        return None
    return mod


MAX_MOE_ROWS = 4096


def moe_w8a8_prefill(x, w13, s13, w2, s2, ids, weights):
    """Run raw channel-scaled experts. The router must supply nine valid IDs.

    Return None for other layouts or older BoltOps builds. Keep the chosen
    tiles local to this call, independent of the global JSON config cache.
    """
    m = x.size(0)
    if not x.is_cuda or not (m == 3 or 5 <= m <= MAX_MOE_ROWS):
        return None
    for buf, shape, dtype in (
        (x, (m, 2048), torch.bfloat16),
        (w13, (257, 1024, 2048), torch.int8),
        (s13, (257, 1024, 1), torch.float32),
        (w2, (257, 2048, 512), torch.int8),
        (s2, (257, 2048, 1), torch.float32),
        (ids, (m, 9), torch.int32),
        (weights, (m, 9), torch.float32),
    ):
        if (
            buf.shape != shape
            or buf.dtype != dtype
            or buf.device != x.device
            or not buf.is_contiguous()
        ):
            return None
    ops = _boltops()
    if ops is None:
        return None

    with torch.cuda.device(x.device):
        # Sorting and both GEMMs must agree on the padded expert tile.
        # Keep sparse MTP3 routes small and widen tiles for long prompts.
        if m <= 1024:
            bm = 16 if m <= 256 else 32
        else:
            bm = 64 if m <= 2048 else 128
        bn, bk = (64, 256) if m in (8, 12, 16) else (128, 128)
        cfg = dict(
            BLOCK_SIZE_M=bm,
            BLOCK_SIZE_N=bn,
            BLOCK_SIZE_K=bk,
            GROUP_SIZE_M=1,
            COMBINE_SCALE_LOAD=False,
            num_warps=4,
        )
        sorted_ids, sorted_weights, experts, count, _, out = ops.moe_sorting_ck(
            ids, weights, 257, 2048, x.dtype, bm
        )
        down = x.new_empty((m, 9, 2048))
        up = down.view(-1)[: m * 9 * 1024].view(m, 9, 1024)

        def project(a, b, c, scale, sw, routes):
            ops.invoke_fused_moe_kernel(
                a,
                b,
                c,
                scale,
                sw,
                None,
                weights,
                ids,
                sorted_ids,
                sorted_weights,
                experts,
                count,
                False,
                routes,
                compute_type=tl.bfloat16,
                use_int8_w8a8=True,
                per_channel_quant=True,
                ck_sorting=True,
                ck_topk=9,
                config=cfg.copy(),
            )

        a, scale = ops.per_token_quant_triton(x, quant_dtype=torch.int8)
        project(a, w13, up, scale, s13, 9)
        # Fold each routing weight into the second activation scale exactly once.
        a, scale = ops.triton_activation_quant(
            up.view(-1, 1024), "silu", True, torch.int8, row_multiplier=weights.view(-1)
        )
        project(a, w2, down, scale, s2, 1)
        ops.triton_moe_sum(down, out)
    return out
