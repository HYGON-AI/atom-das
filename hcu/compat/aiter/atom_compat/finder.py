# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Catch-all for `aiter.*` submodules aiter-das does not ship.

ATOM imports a long tail of aiter internals at module scope. Many belong to
code paths this project does not bring up (MLA sparse, MXFP4, the sglang/vllm
plugins), yet the import itself has to succeed or the whole model package never
loads.

This finder is appended to the *end* of ``sys.meta_path``, so it only runs when
every real finder has already failed. It fabricates a module whose attributes
are functions that raise ``NotImplementedError`` naming the symbol. Import
succeeds; use fails loudly at the call site instead of producing wrong numbers.

Set ``ATOM_COMPAT_STRICT=1`` to turn it off while porting a new path -- then a
missing module surfaces as a normal ``ModuleNotFoundError``.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys
import types

_PREFIX = "aiter."
_installed = False

# Modules that must fail their import so ATOM's own ``try/except ImportError``
# fallback runs. Fabricating them is worse than useless: the import succeeds,
# the fallback is skipped, and the first *call* fails at module scope.
#
# `fast_launch` is the case that taught us this -- atom/utils/block_convert.py
# has a working fallback right next to the import.
BYPASS = {
    "aiter.ops.triton.utils.fast_launch",
}

# Third-party adapters in the same image can be *more* helpful than us: the
# container that ships an SGLang HCU adapter returns a "call raises
# NotImplementedError" object for symbols it has not ported, through a
# `builtins.__import__` wrapper. That defeats the same fallback BYPASS
# protects: the import succeeds, ATOM's `except ImportError` never runs, and the
# failure lands at module scope. Marking the name `None` in ``sys.modules`` is
# CPython's documented way to make it unimportable, and every importer --
# including theirs -- consults that table first.
FORCE_IMPORT_ERROR = BYPASS


def _make_refusal(module_name: str, attr: str):
    def _refuse(*args, **kwargs):
        raise NotImplementedError(
            f"{module_name}.{attr} is not available: aiter-das does not ship "
            "this module and the ATOM path that calls it is not ported to HCU. "
            "Add a real adapter entry before using it."
        )

    _refuse.__name__ = attr
    return _refuse


def _build_module(fullname: str) -> types.ModuleType:
    mod = types.ModuleType(fullname)
    mod.__doc__ = (
        f"hcu stand-in for {fullname}: attribute access returns a callable "
        "that raises NotImplementedError."
    )

    def __getattr__(name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return _make_refusal(fullname, name)

    mod.__getattr__ = __getattr__  # PEP 562
    return mod


class _RefusalLoader(importlib.abc.Loader):
    def __init__(self, fullname: str):
        self.fullname = fullname

    def create_module(self, spec):
        return _build_module(self.fullname)

    def exec_module(self, module):
        return None


class _AiterRefusalFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_PREFIX):
            return None
        if fullname in BYPASS:
            return None
        if fullname in sys.modules:
            return None
        # Only fabricate when the *parent* package is real, so a typo in a
        # top-level name still fails normally.
        parent = fullname.rpartition(".")[0]
        if parent and parent not in sys.modules:
            return None
        return importlib.machinery.ModuleSpec(
            fullname, _RefusalLoader(fullname), is_package=True
        )


def _packageify_loaded() -> list[str]:
    """Give already-imported plain ``aiter.*`` modules an empty ``__path__``.

    CPython raises ``'x' is not a package`` *before* consulting ``sys.meta_path``
    when the parent is a plain module, so the finder never gets a chance. An
    empty ``__path__`` turns the parent into a (childless) package and lets the
    normal finder chain run -- which then falls through to us.
    """
    touched = []
    for name, mod in list(sys.modules.items()):
        if not name.startswith(_PREFIX) or not isinstance(mod, types.ModuleType):
            continue
        # Read the dict, not hasattr: a stand-in module may implement
        # __getattr__ (PEP 562) and that must not run while we walk sys.modules.
        if "__path__" in mod.__dict__:
            continue
        mod.__path__ = []
        spec = getattr(mod, "__spec__", None)
        if spec is not None:
            spec.submodule_search_locations = []
        touched.append(name)
    return touched


def _force_import_errors() -> list[str]:
    """Make ``FORCE_IMPORT_ERROR`` unimportable no matter who else fabricates it."""
    forced = []
    for name in FORCE_IMPORT_ERROR:
        if sys.modules.get(name, True) is None:
            continue
        sys.modules[name] = None
        forced.append(name)
    return forced


def install() -> bool:
    """Append the finder once. Returns True if it was added by this call."""
    global _installed
    if os.environ.get("ATOM_COMPAT_STRICT"):
        return False
    if _installed:
        return False
    sys.meta_path.append(_AiterRefusalFinder())
    _packageify_loaded()
    _force_import_errors()
    _installed = True
    return True
