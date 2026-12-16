# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""ATOM expected names that aiter-das does not provide.

Every shim here is *additive*: `bootstrap` only sets an attribute (or registers
a submodule) when aiter does not already have it, so a future aiter-das release
that implements the real thing silently takes over.

Three kinds of entry live here:

* ``REGISTRY``       -- attributes on the ``aiter`` package (``aiter.topk_select``)
* ``SUBMODULES``     -- modules ATOM imports as ``aiter.<name>`` that aiter-das
                        lacks (``aiter.rotary_embedding``)
* ``MODULE_ATTRS``   -- attributes on an existing aiter submodule
                        (``aiter.ops.shuffle.interleave_gate_up_rows``)
"""

from __future__ import annotations

from aiter.ops.triton import unified_attention

from . import cache_root as cache_ops, chip_info, dist, flydsl_shim, fp4, ops_shim, topk

# Attributes ATOM pulls directly off the ``aiter`` package.
REGISTRY = {
    "get_gfx_runtime": chip_info.get_gfx_runtime,
    "topk_select": topk.topk_select,
    "top_k_per_row_prefill": topk.top_k_per_row_prefill,
    "top_k_per_row_decode": topk.top_k_per_row_decode,
    "topk_gating": topk.topk_gating,
    # aiter re-exports a handful of ops at package level; ATOM imports several
    # of these straight off `aiter`, so they need the same treatment.
    "concat_and_cache_mla": ops_shim.CACHE["concat_and_cache_mla"],
    "get_mla_decode_shape_support": ops_shim.ATTENTION["get_mla_decode_shape_support"],
    # aiter-das *has* these in aiter.ops.cache, it just does not re-export them
    # at package level the way ATOM's call sites expect (`aiter.reshape_and_cache`).
    "reshape_and_cache": cache_ops.reshape_and_cache,
    "reshape_and_cache_flash": cache_ops.reshape_and_cache_flash,
    **ops_shim.ROOT,
}

# Modules ATOM imports as ``aiter.<name>``.
SUBMODULES = {
    "ops.triton._triton_kernels.attention.mla": "adapter.aiter_adapter.attention.mla",
    "rotary_embedding": "compat.aiter.atom_compat.rope",
    "ops.flydsl.moe_common": "compat.aiter.atom_compat.flydsl_shim",
    # Qwen4's QSA guard reads `.PAGE_SIZE` off this module; the finder's stub
    # makes attribute access a refusal callable and has no such attribute.
    "ops.flydsl.kernels.mqa_logits": "compat.aiter.atom_compat.flydsl_mqa_logits",
    # Qwen4's GDN layers probe these; the probe must answer False, not raise.
    "ops.flydsl.linear_attention_kernels": "compat.aiter.atom_compat.flydsl_gdn",
    "ops.flydsl.linear_attention_prefill_kernels": (
        "compat.aiter.atom_compat.flydsl_gdn"
    ),
    # Qwen4's QSA layer imports three probes from here at module scope.
    "ops.qsa": "compat.aiter.atom_compat.qsa",
    "ops.triton.gluon.pa_decode_gluon": "compat.aiter.atom_compat.gluon",
    # Not in aiter-das, but Qwen4 calls it on every attention layer.
    "ops.fused_qk_rmsnorm_group_quant": "compat.aiter.atom_compat.qk_rmsnorm",
    # MLA-only modules absent from aiter-das; import must succeed, calls refuse.
    "ops.triton.attention.mla": "compat.aiter.atom_compat.refuse",
    "ops.triton.kv_cache": "compat.aiter.atom_compat.refuse",
    "ops.triton.gather_kv_b_proj": "compat.aiter.atom_compat.refuse",
    "ops.triton.fusions": "compat.aiter.atom_compat.refuse",
    "ops.triton.fusions.fused_bf16_bmm_cat_quant_pad_mla": "compat.aiter.atom_compat.refuse",
    "ops.triton.fusions.fused_kv_cache": "compat.aiter.atom_compat.refuse",
}

# Attributes on existing submodules. Injected only when absent.
MODULE_ATTRS = {
    "aiter.ops.triton.attention": {"unified_attention": unified_attention},
    "aiter.ops.shuffle": ops_shim.SHUFFLE,
    "aiter.ops.topk": ops_shim.TOPK,
    "aiter.ops.cache": ops_shim.CACHE,
    "aiter.ops.attention": ops_shim.ATTENTION,
    "aiter.dist.parallel_state": dist.PARALLEL_STATE,
    "aiter.utility.fp4_utils": fp4.FP4_UTILS,
    "aiter.jit.utils.chip_info": chip_info.CHIP_INFO,
}

__all__ = ["REGISTRY", "SUBMODULES", "MODULE_ATTRS"]
