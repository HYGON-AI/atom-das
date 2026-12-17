# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Bind the GEMM adapter only in ATOM modules that need it."""

import inspect

from adapter.atom_adapter import posthoc

_installed = False


def install() -> list[str]:
    global _installed
    if _installed:
        return []

    try:
        from aiter.tuned_gemm import TunedGemm
    except ImportError as exc:
        return [f"skipped (aiter.tuned_gemm unavailable: {exc})"]

    if (
        getattr(TunedGemm, "handles_kernel_mismatch", False)
        and "out" in inspect.signature(TunedGemm.mm).parameters
        and hasattr(TunedGemm, "_bf16_solution")
    ):
        return []

    from adapter.aiter_adapter.tuned_gemm import bind

    notes = []
    for name in ("linear", "embed_head", "qwen4_exp.hyperconnection"):
        notes.extend(posthoc.install(f"atom.model_ops.{name}", bind))
    _installed = True
    return notes
