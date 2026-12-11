# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""`aiter.jit.utils.chip_info` additions."""

from __future__ import annotations


def get_gfx_runtime() -> str:
    """The gfx of the card we are running on.

    ATOM calls this in ~20 places to branch on architecture. aiter-das spells
    the same probe ``get_gfx()`` (KFD sysfs first, ``GPU_ARCHS`` only as a
    fallback), so this is a pure rename -- no behaviour of our own.
    """
    from aiter.jit.utils.chip_info import get_gfx

    return get_gfx()


CHIP_INFO = {
    "get_gfx_runtime": get_gfx_runtime,
}
