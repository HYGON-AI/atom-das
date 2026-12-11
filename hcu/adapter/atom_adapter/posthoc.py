# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Run a patch right after an ATOM module finishes importing.

Bootstrap runs at interpreter start, when ``atom`` is not importable yet; the
thing being patched is a function inside a module that ATOM only imports when a
model is loaded. A finder in ``sys.meta_path`` wraps that one module's loader,
so the patch lands after ``exec_module`` and before any caller sees the
namespace -- no polling, no second thread, and an interpreter that never imports
ATOM pays only one dict lookup per import.

Several patches share one finder: registering a second target does not walk
``sys.meta_path`` again.
"""

from __future__ import annotations

import importlib.abc
import sys

_HOOKS: dict[str, list] = {}
_installed = False

#: What each hook actually changed, once it ran. Read by whoever logged last.
applied: list[str] = []


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, wrapped, hooks):
        self._wrapped = wrapped
        self._hooks = hooks

    def create_module(self, spec):
        return self._wrapped.create_module(spec)

    def exec_module(self, module):
        self._wrapped.exec_module(module)
        for hook in self._hooks:
            note = hook(module)
            if note:
                applied.append(note)
                print(f"[hcu] {note}", file=sys.stderr)


class _PostImportFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        hooks = _HOOKS.get(fullname)
        if hooks is None or fullname in sys.modules:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        spec.loader = _PostImportLoader(spec.loader, hooks)
        return spec


def install(target: str, hook) -> list[str]:
    """``hook(module)`` runs after ``target`` is executed; returns a note or None."""
    global _installed
    _HOOKS.setdefault(target, []).append(hook)
    notes = [f"post-import hook {hook.__name__} armed for {target}"]
    if not _installed:
        sys.meta_path.insert(0, _PostImportFinder())
        _installed = True
    return notes
