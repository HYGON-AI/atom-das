# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Stand-in for ``aiter.ops.flydsl.moe_common``.

ATOM imports ``GateMode`` from it at module scope in ``atom/model_ops/moe.py``,
which is on every model's import chain even for a dense one. aiter-das has the
same enum in ``aiter.fused_moe_types``; the FlyDSL MoE kernels that module also
describes are not present, and nothing on the Qwen3 dense path calls them.
"""

from __future__ import annotations

from aiter.fused_moe_types import GateMode

__all__ = ["GateMode"]


def __getattr__(name: str):
    raise AttributeError(
        f"aiter.ops.flydsl.moe_common: {name!r} is part of the FlyDSL MoE stack, "
        "which aiter-das does not ship and this target does not use."
    )
