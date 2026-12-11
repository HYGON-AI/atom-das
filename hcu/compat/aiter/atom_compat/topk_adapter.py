# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Route ``topk_softmax`` to the extended adapter when aiter-das has the short one.

Trigger, not policy: the swap happens only when the installed
``aiter.topk_softmax`` does not accept ``num_fused_shared_experts``. If
aiter-das grows that parameter, this module does nothing and the real
implementation takes over -- the same rule the rest of ``compat`` follows.

ATOM imports the name inside the call site
(``from aiter import topk_softmax`` in ``atom/model_ops/topK.py``), so both the
package attribute and the defining module are replaced at bootstrap.

Why not ``signature_compat``: three of the extra arguments change behaviour
(which columns are routed, which rows are padded), so there is no "no-effect"
value to absorb. The replacement is one module in
``adapter/aiter_adapter/moe/`` with an eager reference test
(``matrix/test_topk_softmax_adapter.py``).
"""

from __future__ import annotations

import inspect

_installed: list[str] = []


def install() -> list[str]:
    import aiter
    import aiter.ops.moe_op as moe_op

    if _installed:
        return _installed

    original = getattr(aiter, "topk_softmax", None)
    if original is None:
        return []
    try:
        params = inspect.signature(original).parameters
    except (TypeError, ValueError):  # pragma: no cover - opaque custom op
        params = {}

    if "num_fused_shared_experts" in params:
        return []

    from adapter.aiter_adapter.moe.topk_softmax import set_original, topk_softmax

    # Explicit, because `aiter.ops.moe_op.topk_softmax` becomes this wrapper
    # two lines later: a lazy import inside the wrapper would call itself.
    set_original(original)
    aiter.topk_softmax = topk_softmax
    if getattr(moe_op, "topk_softmax", None) is original:
        moe_op.topk_softmax = topk_softmax
    _installed.append(
        "aiter.topk_softmax -> adapter (aiter-das takes 5 arguments; ATOM "
        "passes fused shared experts, their scoring function and num_valid_rows)"
    )
    return _installed
