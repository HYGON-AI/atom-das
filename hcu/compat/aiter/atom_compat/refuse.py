# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""A module stand-in that refuses every attribute with a clear message.

Several MLA-only modules that ATOM imports at module scope are absent from
aiter-das (``aiter.ops.triton.attention.mla``, ``...kv_cache``,
``...gather_kv_b_proj``, ``...fusions.*``). They sit on the import chain of
every model but are only *called* by the MLA path, which this project does not
bring up.

Rather than one near-identical file per module, all of them point at this one:
attribute access returns a callable that raises ``NotImplementedError`` naming
the symbol. Import succeeds; calling fails loudly at the call site instead of
producing wrong numbers.

The real module name is recovered from ``__name__`` so the message points at
what the caller actually imported.
"""

from __future__ import annotations

import sys


def _make_refusal(module_name: str, attr: str):
    def _refuse(*args, **kwargs):
        raise NotImplementedError(
            f"{module_name}.{attr} is not ported to HCU. It belongs to the MLA "
            "path, which this project has not brought up; the ATOM call site "
            "needs a real adapter entry before it can run here."
        )

    _refuse.__name__ = attr
    return _refuse


def __getattr__(name: str):
    if name.startswith("__"):
        raise AttributeError(name)
    return _make_refusal(sys.modules[__name__].__name__, name)
