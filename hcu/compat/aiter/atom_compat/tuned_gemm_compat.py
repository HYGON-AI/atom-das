# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Survive a tuned-GEMM table that was tuned on a different stack.

``aiter/configs/tuned_gemm.csv`` ships hipblaslt solution indices together with
the kernel name each index resolved to on the machine that produced the table.
``TunedGemm.load_best_sols`` asserts that the names still match::

    error: gradlib tune gemm not match the current environment, need re-tune!!!

That is a correct check -- a solution index means nothing if the library
renumbers its kernels -- but it aborts the whole model over a *performance*
table. Here we demote it: keep the mismatch visible in the log and fall back to
the untuned path (``apply_torch_mm``). The underlying BLAS can change BF16
accumulation order with the GEMM row count on gfx938. See the Qwen4
per-request prefill option in the HCU README.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("atom")

_installed = False


def _add_out_keyword() -> list[str]:
    """Accept ``out=`` on ``TunedGemm.mm`` when aiter-das only returns a tensor.

    ATOM's ``LinearBase.forward`` writes GEMM output into a caller-provided
    buffer (``tgemm.mm(..., out=out)``) to avoid an extra allocation. aiter-das'
    ``mm`` has no such parameter. Compute as usual and copy: same numbers, one
    extra copy, and the caller's buffer contract holds.
    """
    import inspect

    from aiter.tuned_gemm import TunedGemm

    original = TunedGemm.mm
    if getattr(original, "__atom_compat_out__", False):
        return []
    if "out" in inspect.signature(original).parameters:
        return []

    def mm(
        self,
        inp,
        weights,
        bias=None,
        otype=None,
        scale_a=None,
        scale_b=None,
        scale_c=None,
        out=None,
    ):
        y = original(self, inp, weights, bias, otype, scale_a, scale_b, scale_c)
        if out is None:
            return y
        out.copy_(y)
        return out

    mm.__atom_compat_out__ = True
    mm.__name__ = "mm"
    TunedGemm.mm = mm
    return ["TunedGemm.mm: out= emulated with a copy (no in-place GEMM)"]


def install() -> list[str]:
    global _installed
    if _installed:
        return []

    try:
        from aiter.tuned_gemm import TunedGemm
    except ImportError as exc:  # pragma: no cover
        return [f"skipped (aiter.tuned_gemm unavailable: {exc})"]

    if getattr(TunedGemm, "handles_kernel_mismatch", False):
        _installed = True
        return _add_out_keyword()

    original = TunedGemm.load_best_sols

    def load_best_sols(self):
        try:
            original(self)
        except AssertionError as exc:
            logger.warning(
                "aiter tuned GEMM table does not match this environment; "
                "falling back to the untuned GEMM path. (%s)",
                str(exc).splitlines()[0] if str(exc) else "kernel name mismatch",
            )
            # Empty frame: create_ds() then builds no solutions and query_sol
            # returns (0, 0), i.e. apply_torch_mm.
            self.bestsols = self.bestsols.iloc[0:0]

    load_best_sols.__atom_compat__ = True
    TunedGemm.load_best_sols = load_best_sols
    _installed = True
    return [
        "TunedGemm.load_best_sols: falls back to untuned on a table mismatch",
        *_add_out_keyword(),
    ]
