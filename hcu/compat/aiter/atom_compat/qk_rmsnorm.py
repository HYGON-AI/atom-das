# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""``aiter.ops.fused_qk_rmsnorm_group_quant`` supplied by the adapter.

ATOM imports this module at the top of ``atom/model_ops/layernorm.py`` and calls
it from ``GemmaRMSNorm``, so importing it must succeed even though aiter-das
does not ship it. Left to the finder's catch-all, the import would succeed but
every call would raise; Qwen4 reaches the call on the first attention layer.

The implementation (RMSNorm + residual add, FP8 quant refused) lives in
``adapter/aiter_adapter/norm/qk_rmsnorm.py`` with a reference test in
``matrix/test_qk_rmsnorm_adapter.py``. This module is only the aiter-shaped
name for it, so the call sites stay untouched.
"""

from __future__ import annotations

from adapter.aiter_adapter.norm.qk_rmsnorm import (
    fused_qk_rmsnorm_group_quant,
    fused_qk_rmsnorm_per_token_quant,
)

__all__ = ["fused_qk_rmsnorm_group_quant", "fused_qk_rmsnorm_per_token_quant"]
