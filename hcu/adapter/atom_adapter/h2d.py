# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Reuse of a compiled Triton kernel handle fails on this Triton/HCU driver.

``atom/utils/packed_h2d.py`` launches ``scatter_packed_words`` once, keeps the
compiled kernel and re-invokes it with a new grid::

    self.kernel = self.launch[grid](self.device, self.destinations, self.wide, ...)
    ...
    self.kernel[grid](self.device, self.destinations, self.wide)

On triton 3.7's HCU driver that second call dies inside the launcher::

    TypeError: function takes exactly 17 arguments (16 given)

i.e. the *cached* handle is invoked through a code path the freshly launched one
is not. Nothing about the values is wrong -- this is the handle-reuse shortcut
ATOM takes on the assumption that the driver supports it.

The adaptation sets ``kernel = None`` before each submit, which makes ATOM take
its own first-call path (``self.launch[grid](...)``) again. The Triton JIT
cache still serves the compiled binary, so the cost is a cache lookup per
submit, not a recompile.

Applied by a post-import hook rather than at bootstrap, so this module costs an
interpreter that never imports ATOM exactly nothing.
"""

from __future__ import annotations

from adapter.atom_adapter import posthoc

_TARGET = "atom.utils.packed_h2d"


def _patch(module) -> str | None:
    cls = getattr(module, "PackedCopy", None)
    if cls is None or getattr(cls.submit, "__atom_compat__", False):
        return None

    original = cls.submit

    def submit(self, counts):
        # Force the first-call path; see the module docstring for why.
        self.kernel = None
        return original(self, counts)

    submit.__atom_compat__ = True
    cls.submit = submit
    return "PackedCopy.submit: does not reuse the compiled kernel handle"


def install() -> list[str]:
    return posthoc.install(_TARGET, _patch)
