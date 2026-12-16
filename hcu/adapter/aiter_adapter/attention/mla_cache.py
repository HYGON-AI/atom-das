# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Plain paged MLA cache writer for latent and pre-rotated key slices."""

import torch
import triton
import triton.language as tl


@triton.jit
def _store(
    Latent,
    Rope,
    Cache,
    Slots,
    Scale,
    slots,
    ld,
    rd,
    page_stride,
    token_stride,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row).to(tl.int64)
    if slot >= 0 and slot < slots:
        out = Cache + slot // PAGE * page_stride + (slot % PAGE) * token_stride
        a = tl.arange(0, triton.next_power_of_2(D))
        b = tl.arange(0, triton.next_power_of_2(R))
        x = tl.load(Latent + row * ld + a, a < D, 0.0)
        y = tl.load(Rope + row * rd + b, b < R, 0.0)
        if Scale is not None:
            s = tl.load(Scale)
            x = tl.clamp(x.to(tl.float32) / s, -448.0, 448.0)
            y = tl.clamp(y.to(tl.float32) / s, -448.0, 448.0)
        tl.store(out + a, x, a < D)
        tl.store(out + D + b, y, b < R)


def write_mla(ckv, k_pe, cache, mapping, dtype, scale):
    if (
        ckv.ndim != 2
        or k_pe.ndim != 2
        or ckv.size(0) != k_pe.size(0)
        or ckv.stride(1) != 1
        or k_pe.stride(1) != 1
        or ckv.dtype != k_pe.dtype
    ):
        raise ValueError(
            "expected matching latent and RoPE rows with unit inner stride"
        )
    n, d = ckv.shape
    r = k_pe.size(1)
    if (
        cache.ndim != 3
        or cache.size(1) == 0
        or cache.size(2) != d + r
        or cache.stride(2) != 1
        or min(d, r) <= 0
        or max(d, r) > 4096
    ):
        raise ValueError("expected [pages, page_size, latent + rope] cache")
    if (
        mapping.ndim != 1
        or mapping.numel() != n
        or not mapping.is_contiguous()
        or mapping.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected one contiguous integer slot per input")
    if not cache.is_cuda or any(x.device != cache.device for x in (ckv, k_pe, mapping)):
        raise ValueError("MLA inputs must share a GPU")
    if dtype in ("fp8", "fp8_e4m3"):
        if cache.dtype != torch.float8_e4m3fn or ckv.dtype not in (
            torch.bfloat16,
            torch.float16,
        ):
            raise NotImplementedError("expected BF16/FP16 to E4M3FN")
        if (
            not isinstance(scale, torch.Tensor)
            or scale.numel() != 1
            or scale.dtype != torch.float32
            or scale.device != cache.device
        ):
            raise ValueError("FP8 MLA requires one device FP32 scale")
    else:
        expected = {
            "auto": ckv.dtype,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }.get(dtype)
        if (
            cache.dtype != expected
            or ckv.dtype != expected
            or expected not in (torch.float16, torch.bfloat16)
        ):
            raise ValueError("expected matching unquantized MLA dtypes")
        scale = None
    if n:
        with torch.cuda.device(cache.device):
            _store[(n,)](
                ckv,
                k_pe,
                cache,
                mapping,
                scale,
                cache.size(0) * cache.size(1),
                ckv.stride(0),
                k_pe.stride(0),
                cache.stride(0),
                cache.stride(1),
                cache.size(1),
                d,
                r,
            )
