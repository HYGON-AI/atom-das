# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4's sparse-GQA split-K reduce needs an aiter Triton kernel we do not have.

``atom/model_ops/qwen4_exp/ops/qsa_split_k.py`` merges the per-split partials of
``qsa_sparse_paged_gqa`` with ``_mla_decode_fwd_reduce_kernel`` from
``aiter.ops.triton._triton_kernels.attention.mla`` -- a module aiter-das does not
ship. The catch-all finder makes the *import* succeed with a refusal callable,
and the call then dies at ``kernel[(tokens, heads)]`` with
``'function' object is not subscriptable``.

The kernel merges base-2 running max/sum partials; writing a stand-in from
memory would be inventing the merge's arithmetic, and a wrong scale there is
silent -- the output stays numerically plausible and simply wrong. So this does
the other thing the code already supports: ``kv_splits == 1`` makes
``split_k_buffers`` alias ``out`` and ``reduce_split_k`` return immediately, so
no reduce is needed at all.

The cost is real and is not hidden: with one split, each (token, head) program
walks the whole row range instead of a slice of it. Prefill throughput will be
below what the split-K kernel gives; ``ATOM_QSA_KV_SPLITS=<n>`` opts back into
the heuristic once the aiter kernel is ported (and will fail loudly until then,
which is the intended signal). The opt-in TP1 W8A8 path has its own
FlyDSL reduction for the portable sparse kernel.
"""

from __future__ import annotations

import os

from adapter.atom_adapter import posthoc

_TARGET = "atom.model_ops.qwen4_exp.ops.qsa"
_ENV = "ATOM_QSA_KV_SPLITS"


def _patch(module) -> str | None:
    heuristic = getattr(module, "_kv_splits_heuristic", None)
    if heuristic is None or getattr(heuristic, "__atom_compat__", False):
        return None
    if (
        os.environ.get("ATOM_HCU_QWEN4_W8A8") == "1"
        and os.environ.get("ATOM_HCU_QWEN4_FLYDSL_QSA") == "1"
    ):
        from .qsa_flydsl import reduce_split_k

        def splits(T, kv_heads, topk, *args, **kwargs):
            if T in (1, 4) and kv_heads == 2 and topk >= 512:
                return 64 if T == 1 else 16
            return 1

        splits.__atom_compat__ = True
        module.reduce_split_k = reduce_split_k
        module._kv_splits_heuristic = splits
        return "Qwen4 W8A8: FlyDSL sparse GQA reduce for 1/4 rows on gfx936"
    if os.environ.get(_ENV):
        return None  # the caller asked for the heuristic; leave it alone

    def _one_split(*args, **kwargs) -> int:
        return 1

    _one_split.__atom_compat__ = True
    _one_split.__doc__ = (
        "Split-K disabled: aiter's `_mla_decode_fwd_reduce_kernel` is not "
        "shipped by aiter-das, and `kv_splits == 1` needs no reduce."
    )
    module._kv_splits_heuristic = _one_split
    return (
        "qsa: kv_splits fixed to 1 (aiter's MLA split-K reduce kernel is not "
        f"available; set {_ENV}=<n> to use the heuristic anyway)"
    )


def install() -> list[str]:
    return posthoc.install(_TARGET, _patch)
