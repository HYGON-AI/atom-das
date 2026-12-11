# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Make aiter's ``@compile_ops`` survive torch 2.13's stricter schema inference.

ATOM imports ``aiter.ops.mha`` at module scope (via ``atom/model_ops/
attention_mha.py``), and that module registers ``mha_fwd`` and friends with
``@compile_ops`` at import time. ``compile_ops`` asks
``torch.library.infer_schema`` to derive a schema from the function signature::

    def mha_fwd(..., gen: Optional[Generator] = None): ...

torch 2.13 rejects two things there:

* ``Optional[torch._C.Generator]`` is not an accepted parameter type;
* the function carries no return annotation at all.

Either one raises ``ValueError`` during import, so the model never starts.

aiter already has a generator that handles both cases --
``aiter.jit.utils.torch_guard.generate_schema`` emits ``Generator?`` for the
generator and ``Any`` for a missing return -- and it is reached through
``MANUAL_SCHEMA_OPS``. Upstream has the MHA entries in that list *commented out*,
presumably because ``infer_schema`` worked on the torch version they pinned.
On 2.13 it does not.

So: put the MHA op names back on the list. Uses aiter's own code path, no
inference rewriting of ours, and no permanent patch on ``torch.library``.

Duplicate modules
-----------------
``aiter/jit/core.py`` inserts ``aiter/jit/utils`` into ``sys.path`` and then does
``from torch_guard import torch_compile_guard`` -- an *absolute* import. That
loads ``torch_guard.py`` a second time under the top-level name ``torch_guard``,
with its own module globals and therefore its own ``MANUAL_SCHEMA_OPS``.
Patching only ``aiter.jit.utils.torch_guard`` has no effect on the decorator
``core`` actually hands to ``compile_ops``.

So we patch *every* loaded copy, found by attribute rather than by name. That
also covers ``chip_info``/``cpp_extension``/``file_baton``, which get duplicated
the same way (see ``clones`` in the dev log).
"""

from __future__ import annotations

import sys

# The names are the function names in aiter/ops/mha.py, i.e. exactly the block
# upstream left commented out in MANUAL_SCHEMA_OPS.
_MHA_OPS = (
    "mha_fwd",
    "fmha_v3_fwd",
    "mha_varlen_fwd",
    "mha_bwd",
    "fmha_v3_bwd",
    "mha_varlen_bwd",
    "fmha_v3_varlen_bwd",
    "fmha_v3_varlen_fwd",
    "mha_batch_prefill",
)


def _schema_op_lists() -> list[tuple[str, list]]:
    """Every loaded module that owns a ``MANUAL_SCHEMA_OPS`` list."""
    found = []
    for name, mod in list(sys.modules.items()):
        ops = getattr(mod, "MANUAL_SCHEMA_OPS", None)
        if isinstance(ops, list):
            found.append((name, ops))
    return found


def install() -> list[str]:
    """Register the MHA ops for aiter's manual schema generator."""
    try:
        import aiter.jit.core  # noqa: F401  -- materialises the top-level clone
    except ImportError as exc:  # pragma: no cover
        return [f"skipped (aiter.jit.core unavailable: {exc})"]

    touched = []
    for mod_name, ops in _schema_op_lists():
        added = [n for n in _MHA_OPS if n not in ops]
        ops.extend(added)
        if added:
            touched.append(f"{mod_name}(+{len(added)})")
    if not touched:
        return []
    return [f"aiter MANUAL_SCHEMA_OPS patched: {', '.join(touched)}"]
