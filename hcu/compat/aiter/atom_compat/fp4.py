# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""`aiter.utility.fp4_utils` additions."""

from __future__ import annotations

import torch

# OCP MX FP4 (E2M1): 1 sign, 2 exponent, 1 mantissa. Magnitude table indexed by
# the low three bits; exponent bias is 1, so 0b001..0b111 are 0.5 .. 6.0 and
# 0b000 is zero (there is no subnormal).
_E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def e8m0_to_f32(x: torch.Tensor) -> torch.Tensor:
    """Decode E8M0 exponent bytes into float32.

    E8M0 stores a scale as a bare biased exponent: value == 2 ** (byte - 127).
    aiter-das ships the MXFP4 pack/unpack path but not this decoder, and ATOM
    uses it on a weight-scale tensor before casting to bf16.
    """
    b = x.to(torch.int32)
    out = torch.ldexp(torch.ones_like(b, dtype=torch.float32), b - 127)
    return out


def mxfp4_to_f32(x: torch.Tensor) -> torch.Tensor:
    """Unpack MXFP4 pairs (one byte holds two values, low nibble first).

    Returns float32 with a trailing dimension of ``2 * x.shape[-1]``, matching
    how aiter's unpacker pairs with ``e8m0_to_f32`` scales.
    """
    b = x.to(torch.uint8).to(torch.int32)
    mag = torch.tensor(_E2M1_MAG, dtype=torch.float32, device=x.device)

    lo = b & 0xF
    hi = (b >> 4) & 0xF

    def decode(nib: torch.Tensor) -> torch.Tensor:
        sign = torch.where((nib & 0x8) != 0, -1.0, 1.0)
        return sign * mag[nib & 0x7]

    out = torch.stack((decode(lo), decode(hi)), dim=-1)
    return out.reshape(*x.shape[:-1], -1)


FP4_UTILS = {
    "e8m0_to_f32": e8m0_to_f32,
    "mxfp4_to_f32": mxfp4_to_f32,
}
