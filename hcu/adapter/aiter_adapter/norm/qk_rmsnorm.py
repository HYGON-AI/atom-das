# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""``aiter.ops.fused_qk_rmsnorm_group_quant`` for the unquantized path.

aiter-das ships RMSNorm (``rmsnorm2d_fwd*``) but not the fused Q/K variant that
ATOM's ``GemmaRMSNorm`` and ``DualRMSNormBF16`` call. Qwen4 reaches it on every
attention layer (``qsa_attention.project_qk`` -> ``gemma_rms_norm``), so this is
not an optional path.

The upstream op does up to three things in one launch: RMSNorm, an optional
residual add, and an optional FP8 group quantization of the result. Only the
first two are implemented here; the quantized form (``q_out``/``q_out_scale``)
is refused by name, because writing an FP8 scale by guesswork is how a model
produces plausible-but-wrong logits.

**Not fused across Q and K.** The upstream kernel norms both in one launch;
this one launches the same Triton kernel once per tensor. It removes the
unsupported op, which is the point; a shared launch is a performance change to
make later, with numbers in hand.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["fused_qk_rmsnorm_group_quant", "fused_qk_rmsnorm_per_token_quant"]

_MAX_BLOCK = 65536


@triton.jit
def _rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    res_in_ptr,
    res_out_ptr,
    eps,
    n,
    BLOCK: tl.constexpr,
    HAS_RES: tl.constexpr,
    GEMMA: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    base = row.to(tl.int64) * n
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        r = tl.load(res_in_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        x = x + r
        tl.store(
            res_out_ptr + base + offs,
            x.to(res_out_ptr.dtype.element_ty),
            mask=mask,
        )
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / n
    y = x * tl.rsqrt(var + eps)
    y = y * ((1.0 + w) if GEMMA else w)
    tl.store(out_ptr + base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def _norm(x, weight, eps, out, gemma, residual=None, res_out=None):
    """RMSNorm into ``out``; returns the residual sum when one was asked for."""
    rows, n = x.shape
    if residual is not None:
        res_out = torch.empty_like(x) if res_out is None else res_out
    if rows:
        if n > _MAX_BLOCK:
            raise NotImplementedError(
                f"fused_qk_rmsnorm_group_quant: {n} columns exceeds the "
                f"{_MAX_BLOCK}-column block this kernel handles"
            )
        _rmsnorm_kernel[(rows,)](
            x,
            weight,
            out,
            residual if residual is not None else x,
            res_out if res_out is not None else out,
            float(eps),
            n,
            BLOCK=triton.next_power_of_2(n),
            HAS_RES=residual is not None,
            GEMMA=bool(gemma),
        )
    return res_out


def _refuse_quant(which: str):
    raise NotImplementedError(
        f"aiter.ops.fused_qk_rmsnorm_group_quant: the FP8 {which} path is not "
        "ported to HCU; hcu implements RMSNorm and the residual "
        "add only. Bring this up before running a quantized model that fuses "
        "its QK norm into the quantization."
    )


def _is_fp8(t) -> bool:
    """Exact test beats a name guess: ``k_out`` is the *bf16* output for
    ``DualRMSNormBF16`` and the FP8 output for the quantized form."""
    return "float8" in str(t.dtype) or "fp8" in str(t.dtype)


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
    group_size: int = 128,
    transpose_scale: bool = False,
    gemma_norm: bool = False,
):
    """Upstream signature, quantized forms refused. See the module docstring."""
    for t in (q_out, q_out_scale, k_out_scale):
        if t is not None:
            _refuse_quant("group-quant")
    q_fp8 = q_out is not None and _is_fp8(q_out)
    k_fp8 = k_out is not None and _is_fp8(k_out)
    if q_fp8 or k_fp8:
        _refuse_quant("group-quant")
    # `DualRMSNormBF16` names K's bf16 output `k_out`; the FP8 form puts its
    # unquantized bf16 copy in `k_out_unquantized` instead.
    if k_out_unquantized is None:
        k_out_unquantized = k_out

    if q is not None:
        if q_out_unquantized is None:
            raise NotImplementedError(
                "fused_qk_rmsnorm_group_quant: Q was asked to be normalized but "
                "no q_out_unquantized was given, so there is nowhere to write it"
            )
        _norm(q, q_weight, q_epsilon, q_out_unquantized, gemma_norm, q_residual, q_res_out)
    if k is not None:
        if k_out is None:
            raise NotImplementedError(
                "fused_qk_rmsnorm_group_quant: K was asked to be normalized but "
                "no k_out was given, so there is nowhere to write it"
            )
        _norm(k, k_weight, k_epsilon, k_out, gemma_norm, k_residual, k_res_out)


def fused_qk_rmsnorm_per_token_quant(*args, **kwargs):
    """Per-token FP8 Q quant fused into the same launch -- not ported."""
    _refuse_quant("per-token")
