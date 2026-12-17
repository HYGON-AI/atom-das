# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Keep the single-split workaround for older aiter-das builds.

The compatibility finder may synthesize missing symbols, so only a real
module declaring the QSA reduction ABI can enable automatic splitting.
Explicit W8A8 FlyDSL and user overrides retain their existing precedence.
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
        return "Qwen4 W8A8: FlyDSL sparse GQA reduce for 1/4 rows"
    if os.environ.get(_ENV):
        return None  # the caller asked for the heuristic; leave it alone

    from aiter.ops.triton._triton_kernels.attention import mla

    supports = vars(mla).get("supports_qsa_split_k")
    if supports is not None and supports():
        return None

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
