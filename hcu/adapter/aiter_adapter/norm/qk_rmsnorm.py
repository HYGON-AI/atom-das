# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from aiter-das at 342b104:
#   aiter/ops/fused_qk_rmsnorm_group_quant.py
# SPDX-License-Identifier: MIT

"""Single-launch Q/K RMSNorm for the unquantized group-quant ABI."""

import torch
import triton
import triton.language as tl


@triton.jit
def _norm(row, x, w, y, residual, summed, eps, n: tl.constexpr, GEMMA: tl.constexpr):
    col = tl.arange(0, triton.next_power_of_2(n))
    mask = col < n
    off = row * n + col
    a = tl.load(x + off, mask, 0.0).to(tl.float32)
    if residual is not None:
        a += tl.load(residual + off, mask, 0.0).to(tl.float32)
        if summed is not None:
            tl.store(summed + off, a, mask)
    weight = tl.load(w + col, mask, 0.0).to(tl.float32)
    if GEMMA:
        weight += 1.0
    inv = tl.rsqrt(tl.sum(a * a, 0) / n + eps)
    tl.store(y + off, a * inv * weight, mask)


@triton.jit
def _dual(
    q,
    qw,
    qy,
    qr,
    qs,
    qe,
    k,
    kw,
    ky,
    kr,
    ks,
    ke,
    qrows,
    Q: tl.constexpr,
    K: tl.constexpr,
    GEMMA: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row < qrows:
        if Q > 0:
            _norm(row, q, qw, qy, qr, qs, qe, Q, GEMMA)
    else:
        if K > 0:
            _norm(row - qrows, k, kw, ky, kr, ks, ke, K, GEMMA)


def _check(x, w, y, residual, summed, eps, device):
    if x is None:
        if any(t is not None for t in (w, y, residual, summed)):
            raise ValueError("missing RMSNorm input")
        return 0, 0
    if (
        x.ndim != 2
        or not 0 < x.size(1) <= 65536
        or w is None
        or w.shape != (x.size(1),)
    ):
        raise ValueError("expected a row matrix and one weight per column")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32) or w.dtype not in (
        x.dtype,
        torch.float32,
    ):
        raise TypeError("unsupported RMSNorm dtype")
    if y is None or eps is None or (summed is not None and residual is None):
        raise ValueError("missing RMSNorm output, epsilon or residual")
    for t in (x, y, residual, summed, w):
        if t is None:
            continue
        if not t.is_cuda or not t.is_contiguous() or t.device != device:
            raise ValueError("expected contiguous tensors on the same HIP device")
    for t in (y, residual, summed):
        if t is not None and (t.shape != x.shape or t.dtype != x.dtype):
            raise ValueError("RMSNorm data buffers must match input shape and dtype")
    return x.shape


def fused_qk_rmsnorm_group_quant(
    q_out=None,
    q_out_scale=None,
    q=None,
    q_weight=None,
    q_epsilon=None,
    *,
    q_out_unquantized=None,
    q_res_out=None,
    q_residual=None,
    k_out=None,
    k_out_scale=None,
    k=None,
    k_weight=None,
    k_epsilon=None,
    k_out_unquantized=None,
    k_res_out=None,
    k_residual=None,
    group_size=128,
    transpose_scale=False,
    gemma_norm=False,
):
    """Write Q and/or K with FP32 statistics and optional pre-norm residual."""
    if (
        q_out_scale is not None
        or k_out_scale is not None
        or any(t is not None and t.element_size() == 1 for t in (q_out, k_out))
    ):
        raise NotImplementedError("FP8 group quantization is not ported")
    if q is None and k is None:
        raise ValueError("expected Q or K")
    if (q_out is not None and q_out_unquantized is not None) or (
        k_out is not None and k_out_unquantized is not None
    ):
        raise ValueError("supply only one unquantized output per input")
    device = q.device if q is not None else k.device
    qa = (
        q,
        q_weight,
        q_out if q_out is not None else q_out_unquantized,
        q_residual,
        q_res_out,
        q_epsilon,
    )
    ka = (
        k,
        k_weight,
        k_out if k_out is not None else k_out_unquantized,
        k_residual,
        k_res_out,
        k_epsilon,
    )
    qr, qn = _check(*qa, device)
    kr, kn = _check(*ka, device)
    if qr + kr:
        with torch.cuda.device(device):
            _dual[(qr + kr,)](*qa, *ka, qr, qn, kn, gemma_norm)


def fused_qk_rmsnorm_per_token_quant(*args, **kwargs):
    raise NotImplementedError("FP8 per-token Q/K quantization is not ported")
