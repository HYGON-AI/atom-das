# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Stand-in for ``aiter.ops.triton.gluon.pa_decode_gluon``.

aiter-das has the ``gluon`` package but only ships ``pa_mqa_logits`` in it.
ATOM imports a single capability probe at module scope to decide whether the
Gluon paged-attention decode backend may be selected; on this target it may not.
"""

from __future__ import annotations

__all__ = ["pa_decode_gluon_supports_arch"]


def pa_decode_gluon_supports_arch(*args, **kwargs) -> bool:
    """False: no Gluon PA decode kernel exists for HCU in aiter-das."""
    return False


def __getattr__(name: str):
    raise AttributeError(
        f"aiter.ops.triton.gluon.pa_decode_gluon: {name!r} is not provided; "
        "only the capability probe is stubbed."
    )
