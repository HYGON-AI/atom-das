# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from aiter-das at 342b104:
#   aiter/utility/fp4_utils.py
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Byte-exact MXFP4 and E8M0 conversions used by ATOM."""

import torch
from torch import Tensor
from aiter.utility import dtypes


def e8m0_to_f32(x: Tensor) -> Tensor:
    """Decode unsigned MX scale bytes. 0 encodes 2^-127 and 255 is NaN."""
    if x.dtype not in (torch.uint8, torch.int8, dtypes.fp8_e8m0):
        raise TypeError("expected E8M0 scale bytes")
    code = x.view(torch.uint8).to(torch.int32)
    bits = torch.where(code == 0, 0x00400000, code << 23)
    return torch.where(code == 255, 0x7FC00000, bits).view(torch.float32)


def f32_to_e8m0(x: Tensor) -> Tensor:
    """Encode nonnegative FP32 scales with nearest-even rounding.

    The significand retains only its leading one, so a normal halfway
    value rounds up. Saturate zero/underflow to the smallest scale and
    encode negative inputs, overflow and nonfinite values as NaN.
    """
    if x.dtype != torch.float32:
        raise TypeError("expected FP32 scales")
    bits = x.view(torch.int32)
    exp = (bits >> 23) & 255
    frac = bits & 0x007FFFFF
    rounded = exp + (frac >= torch.where(exp == 0, 0x00600000, 0x00400000))
    return torch.where(x < 0, 255, rounded.clamp_max(255)).to(torch.uint8)


def mxfp4_to_f32(x: Tensor, packed: bool = True) -> Tensor:
    """Unpack E2M1 pairs low nibble first, retaining the sign of zero.

    With packed=False each byte contains one low nibble.
    """
    if x.ndim == 0 or x.dtype not in (torch.uint8, torch.int8, dtypes.fp4x2):
        raise TypeError("expected an array of E2M1 bytes")
    b = x.view(torch.uint8)
    if packed:
        b = torch.stack((b, b >> 4), dim=-1).flatten(-2)
    n = b.to(torch.int32)
    mag = n & 7
    # Normal codes have a one-bit mantissa and exponent bias one.
    bits = torch.where(mag < 2, mag * 0x3F000000, (mag + 252) << 22)
    return (bits | ((n & 8) << 28)).view(torch.float32)


FP4_UTILS = {
    "e8m0_to_f32": e8m0_to_f32,
    "f32_to_e8m0": f32_to_e8m0,
    "mxfp4_to_f32": mxfp4_to_f32,
}
