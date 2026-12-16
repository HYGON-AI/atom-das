# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Package-level re-exports of ``aiter.ops.cache`` ops.

ATOM's call sites use the package namespace (``aiter.reshape_and_cache``), which
is how upstream aiter exposes them. aiter-das defines the same functions in
``aiter.ops.cache`` but does not lift them to the root, so bootstrap copies them
across.

The one adaptation: ATOM passes ``k_scale=None``/``v_scale=None`` for an
unquantized KV cache, while aiter-das' signature declares plain ``float`` and
the torch schema rejects ``None`` before the kernel ever sees it.
``csrc/kernels/cache_kernels.cu`` reads the scales only inside the
``fp8::scaled_convert`` branch, i.e. never for a bf16/fp16 cache, so ``None``
becomes ``1.0`` there -- an identity scale on a path that does not use one. A
quantized dtype with no scale stays a hard error instead of inventing a number.
"""

from __future__ import annotations

import torch
from aiter.ops.cache import reshape_and_cache as _reshape_and_cache
from aiter.ops.cache import reshape_and_cache_flash as _reshape_and_cache_flash

__all__ = ["reshape_and_cache", "reshape_and_cache_flash"]

# kv_cache_dtype values that mean "the cache holds the model dtype as-is".
_UNSCALED_KV_DTYPES = {"auto", "bf16", "fp16"}


def _scales(kv_cache_dtype: str, k_scale, v_scale):
    if k_scale is None or v_scale is None:
        if kv_cache_dtype not in _UNSCALED_KV_DTYPES:
            raise ValueError(
                "reshape_and_cache: k_scale/v_scale are required for "
                f"kv_cache_dtype={kv_cache_dtype!r}; aiter-das cannot default them."
            )
        return (
            1.0 if k_scale is None else k_scale,
            1.0 if v_scale is None else v_scale,
        )
    return k_scale, v_scale


def reshape_and_cache(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    kv_cache_dtype: str,
    k_scale=None,
    v_scale=None,
    asm_layout: bool = False,
):
    if kv_cache_dtype in ("bf16", "fp16"):
        dtype = torch.bfloat16 if kv_cache_dtype == "bf16" else torch.float16
        if any(t.dtype != dtype for t in (key, value, key_cache, value_cache)):
            raise ValueError("cache dtype must match the unquantized input")
        kv_cache_dtype = "auto"
    k_scale, v_scale = _scales(kv_cache_dtype, k_scale, v_scale)
    return _reshape_and_cache(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        kv_cache_dtype,
        k_scale,
        v_scale,
        asm_layout,
    )


def reshape_and_cache_flash(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    kv_cache_dtype: str,
    k_scale=None,
    v_scale=None,
):
    for scale in (k_scale, v_scale):
        if (
            not isinstance(scale, torch.Tensor)
            or scale.dtype != torch.float32
            or scale.device != key.device
            or not scale.numel()
        ):
            raise ValueError("FLASH cache writes require FP32 scales on the input device")
    return _reshape_and_cache_flash(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        kv_cache_dtype,
        k_scale,
        v_scale,
    )
