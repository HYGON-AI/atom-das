# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Route ``unified_attention`` to the adapter when aiter's cannot read SHUFFLE.

Trigger, not policy: the swap happens only when the installed
``aiter.ops.triton.unified_attention.unified_attention`` does not accept
``shuffled_kv_cache``. If aiter-das grows the parameter, this module does
nothing and the real implementation takes over -- the same rule the rest of
``compat`` follows.

Why an override here and not a patch in aiter-das: the aiter kernel's offsets
are the bug, and they live in a file we do not own. The replacement is one
Triton module in ``adapter/aiter_adapter/attention/`` that has an eager
reference test (``matrix/test_attention_adapter.py``), so it can be diffed,
retested and deleted. An aiter upgrade cannot silently lose the fix, and a
silent behaviour change cannot hide: the module log line names the swap.

ATOM binds the name at import time
(``from aiter.ops.triton.unified_attention import unified_attention``), which
is why the swap has to happen at bootstrap, before ``atom`` is imported.
"""

from __future__ import annotations

import inspect

_installed: list[str] = []


def install() -> list[str]:
    import aiter.ops.triton.unified_attention as target

    if _installed:
        return _installed

    original = target.unified_attention
    try:
        params = inspect.signature(original).parameters
    except (TypeError, ValueError):  # pragma: no cover
        params = {}

    if "shuffled_kv_cache" in params:
        return []

    from adapter.aiter_adapter.attention.unified_attention import unified_attention

    target.unified_attention = unified_attention
    _installed.append(
        "aiter.ops.triton.unified_attention -> adapter (aiter's copy has no "
        "shuffled_kv_cache branch; SHUFFLE pools would be read at wrong offsets)"
    )
    return _installed
