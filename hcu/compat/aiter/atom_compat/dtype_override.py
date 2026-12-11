# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The one deliberate override: ``aiter.dtypes.fp8`` on a card without native FP8.

``aiter.dtypes.fp8`` is a *float8* dtype on gfx938 (``torch.float8_e4m3fn``)
but falls back to ``torch.uint8`` on gfx936, because gfx936 has no native FP8
conversion. ATOM is written against the float8 spelling: it does
``torch.finfo(dtypes.fp8).max`` at module scope in
``atom/model_ops/blockscale_kernels/quantization.py``, which raises
``TypeError`` on ``uint8`` and takes the whole model package down with it.

Importing a BF16 model never touches an FP8 tensor, so restoring the float8
spelling costs nothing on the paths we run. Anything that *does* try to compute
in FP8 on gfx936 still fails later and loudly -- the card has no FP8 hardware,
which is exactly what the rest of the report says.

This is the single place where compat replaces rather than adds, so it is opt-out
via ``ATOM_COMPAT_NO_DTYPE_OVERRIDE=1`` for anyone porting an FP8 path who needs
aiter's own fallback preserved.
"""

from __future__ import annotations

import os

import torch

_ENV_OFF = "ATOM_COMPAT_NO_DTYPE_OVERRIDE"


def install() -> list[str]:
    """Align ``aiter.dtypes.fp8`` with the float8 dtype ATOM expects."""
    if os.environ.get(_ENV_OFF):
        return []

    from aiter import dtypes

    if dtypes.fp8.is_floating_point:
        return []  # gfx938 and friends: already correct

    changed = []
    old = dtypes.fp8
    dtypes.fp8 = torch.float8_e4m3fn
    changed.append(f"aiter.dtypes.fp8: {old} -> {dtypes.fp8}")

    # get_dtype_fp8() recomputes the same fallback; keep the two consistent.
    if hasattr(dtypes, "get_dtype_fp8"):
        try:
            orig = dtypes.get_dtype_fp8

            def get_dtype_fp8(_orig=orig):
                value = _orig()
                return torch.float8_e4m3fn if not value.is_floating_point else value

            dtypes.get_dtype_fp8 = get_dtype_fp8
            changed.append("aiter.dtypes.get_dtype_fp8: uint8 fallback -> float8")
        except Exception:  # pragma: no cover - best effort
            pass

    return changed
