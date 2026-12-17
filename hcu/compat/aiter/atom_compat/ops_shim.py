# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Additions to aiter submodules that aiter-das ships without these names.

Each function either works from basic tensor ops or refuses loudly. A shim that
silently returns a wrong tensor is worse than a missing symbol: the failure
surfaces far away, in a downstream kernel's numbers. Anything not yet ported
raises ``NotImplementedError`` naming the op, so the call site is obvious.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import pa_metadata, topk

_NOT_PORTED = (
    "{name} is not ported to HCU yet. It lives on a path this project has not "
    "brought up (MLA / sglang-vllm plugin / MXFP4). The ATOM call site needs a "
    "real adapter entry before this can be used."
)


def _refuse(name: str):
    def _f(*args, **kwargs):
        raise NotImplementedError(_NOT_PORTED.format(name=name))

    _f.__name__ = name
    return _f


# --------------------------------------------------------------------------
# aiter.ops.shuffle
# --------------------------------------------------------------------------
def interleave_gate_up_rows(t: torch.Tensor) -> torch.Tensor:
    """Interleave the gate half and the up half of a ``[2*n, ...]`` tensor.

    MoE checkpoints store ``w13`` as ``[gate; up]`` stacked on the first dim,
    while the fused gate/up GEMM wants them interleaved row-pair by row-pair:
    ``[gate0, up0, gate1, up1, ...]``. Works for any trailing ranks.
    """
    if not t.ndim or t.shape[0] % 2:
        raise ValueError("interleave_gate_up_rows: expected an even number of gate/up rows")
    n = t.shape[0] // 2
    out = t.new_empty(t.shape)
    out[0::2] = t[:n]
    out[1::2] = t[n:]
    return out


SHUFFLE = {
    "interleave_gate_up_rows": interleave_gate_up_rows,
    "moe_shuffle_scale": _refuse("moe_shuffle_scale"),
    "moe_shuffle_weight": _refuse("moe_shuffle_weight"),
}


# --------------------------------------------------------------------------
# aiter.ops.topk
# --------------------------------------------------------------------------
# ATOM reads these three at import time to decide whether aiter's FlyDSL MoE
# "HERD" fast path may be used. There is no FlyDSL MoE on this target, so the
# feature is off; the bounds only need to exist (the comparison is short-
# circuited by the flag).
TOPK = {
    "_FLYDSL_USE_HERD": False,
    "_FLYDSL_HERD_MIN_M": 0,
    "_FLYDSL_HERD_MAX_M": 0,
    # ATOM passes explicit windows and strides, including packed decode.
    "top_k_per_row_prefill": topk.top_k_per_row_prefill,
    "top_k_per_row_decode": topk.top_k_per_row_decode,
}


# --------------------------------------------------------------------------
# aiter.ops.attention
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class MLADecodeShapeSupport:
    """What ATOM reads off the return value of ``get_mla_decode_shape_support``."""

    supported: bool
    native: bool


def get_mla_decode_shape_support(*args, **kwargs) -> MLADecodeShapeSupport:
    """Always unsupported: MLA decode is not brought up on HCU.

    ATOM uses this as a capability probe and falls back when it is False, so
    answering False is both truthful and the behaviour it already handles.
    """
    return MLADecodeShapeSupport(supported=False, native=False)


ATTENTION = {
    "get_mla_decode_shape_support": get_mla_decode_shape_support,
}


# --------------------------------------------------------------------------
# aiter.ops.cache
# --------------------------------------------------------------------------
def concat_and_cache_mla(
    kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype="auto", scale=None
):
    from adapter.aiter_adapter.attention.mla_cache import write_mla

    write_mla(kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale)


CACHE = {
    "concat_and_cache_mla": concat_and_cache_mla,
    "cp_gather_indexer_k_quant_cache": _refuse("cp_gather_indexer_k_quant_cache"),
    "indexer_k_quant_and_cache": _refuse("indexer_k_quant_and_cache"),
}


# --------------------------------------------------------------------------
# aiter package root -- names ATOM imports straight off `aiter`
# --------------------------------------------------------------------------
# All MLA-only. `atom/model_ops/attention_mla.py` binds them at module scope,
# which puts them on every model's import chain, but a dense Qwen3 never calls
# them. Refusing on call keeps a mis-selected backend from producing numbers.
ROOT = {
    "fused_qk_rope_concat_and_cache_mla": _refuse("fused_qk_rope_concat_and_cache_mla"),
    "get_mla_metadata_v1": _refuse("get_mla_metadata_v1"),
    "get_mla_metadata_info_v1": _refuse("get_mla_metadata_info_v1"),
    "get_pa_metadata_info_v1": pa_metadata.get_pa_metadata_info_v1,
    "get_pa_metadata_v1": pa_metadata.get_pa_metadata_v1,
    "indexer_qk_rope_quant_and_cache": _refuse("indexer_qk_rope_quant_and_cache"),
}
