# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Reject an upstream shuffle marker on raw BF16 expert weights."""

from functools import wraps

import torch
from aiter.fused_moe import fused_moe as _fused_moe
from aiter.fused_moe_layout import fused_moe_prepare_weights as _prepare
from aiter.ops.enum import QuantType


def _check_layout(w1, w2):
    for weight in (w1, w2):
        if (
            weight.dtype == torch.bfloat16
            and getattr(weight, "weight_layout", None) in (None, "raw")
            and getattr(weight, "is_shuffled", False) is True
        ):
            raise ValueError("BF16 expert marked is_shuffled=True cannot be read as raw")


@wraps(_fused_moe)
def fused_moe(hidden_states, w1, w2, *args, **kwargs):
    _check_layout(w1, w2)
    return _fused_moe(hidden_states, w1, w2, *args, **kwargs)


@wraps(_prepare)
def fused_moe_prepare_weights(w1, w2, quant_type=None, *args, **kwargs):
    _check_layout(w1, w2)
    if quant_type is None and w1.dtype == w2.dtype == torch.bfloat16:
        quant_type = QuantType.No
    return _prepare(w1, w2, quant_type, *args, **kwargs)
