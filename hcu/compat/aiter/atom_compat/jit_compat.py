# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Stop aiter's eager JIT type-check from running *inside* torch.compile.

``aiter/jit/core.py``'s eager body guards argument checking with a per-function
flag::

    if not func.arg_checked:
        func.arg_checked = check_args()

and ``check_args`` builds a signature with ``exec(f"from aiter import*\\n...")``.
``exec`` is untraceable, so when an op's *first* call happens while Dynamo is
tracing, Dynamo takes a graph break and falls back to eager for the enclosing
frame. ATOM's compile backend then trips its ``VllmBackend can only be called
once`` assertion, because the break splits the forward into two graphs.

Which op does it first is an ordering accident, and the first offender here is
not even a compute op: ``aiter.tuned_gemm.mm`` calls ``hipb_create_extension()``
(one of ``NONE_WRAPPED_OP``) the first time a GEMM is dispatched.

Two hooks, because decoration is lazy:

* ``compile_ops`` is wrapped so every decorated function is marked as it is
  defined -- ops modules are imported on first use, long after bootstrap, so a
  startup sweep alone cannot see them;
* a startup sweep marks whatever was already imported before us.

Skipping ``check_args`` changes no numerics: it only *checks* argument types,
and aiter's own ``develop=True`` path skips it outright. The sweep sets the flag
by ``setattr`` in a ``try``; it never reads it first, because aiter registers
some of these as torch custom classes and a plain ``getattr`` instantiates a
proxy for them.
"""

from __future__ import annotations

import sys
import types

_SETTABLE = (
    types.FunctionType,
    types.BuiltinFunctionType,
    types.MethodType,
)


def _mark(func) -> None:
    try:
        func.arg_checked = True
    except (AttributeError, TypeError):
        pass


def _mark_deep(obj, seen=None, depth: int = 3) -> None:
    """Mark ``obj`` and whatever it wraps or closes over.

    ``compile_ops`` keeps the decorated function in the closure of the wrapper
    it returns, so the module namespace never holds the object whose
    ``arg_checked`` is read at call time. Walking the closure (and
    ``__wrapped__``) reaches it.
    """
    if depth < 0:
        return
    seen = seen if seen is not None else set()
    if id(obj) in seen:
        return
    seen.add(id(obj))
    _mark(obj)
    for cell in getattr(obj, "__closure__", None) or ():
        try:
            inner = cell.cell_contents
        except ValueError:  # empty cell
            continue
        if isinstance(inner, _SETTABLE):
            _mark_deep(inner, seen, depth - 1)
    inner = getattr(obj, "__wrapped__", None)
    if inner is not None and isinstance(inner, _SETTABLE):
        _mark_deep(inner, seen, depth - 1)


def _sweep_loaded() -> list[str]:
    touched = []
    for mod_name, mod in list(sys.modules.items()):
        if not mod_name.startswith("aiter"):
            continue
        namespace = getattr(mod, "__dict__", None)
        if not namespace:
            continue
        for attr, obj in list(namespace.items()):
            if not isinstance(obj, _SETTABLE) or not hasattr(obj, "__name__"):
                continue
            _mark_deep(obj)
            touched.append(f"{mod_name}.{attr}")
    return touched


def _hook_compile_ops() -> bool:
    import aiter.jit.core as core

    if getattr(core.compile_ops, "__atom_compat_patched__", False):
        return False

    original = core.compile_ops

    def compile_ops(*args, **kwargs):
        decorator = original(*args, **kwargs)

        def marking_decorator(func):
            _mark(func)
            return decorator(func)

        marking_decorator.__atom_compat_patched__ = True
        return marking_decorator

    compile_ops.__atom_compat_patched__ = True
    core.compile_ops = compile_ops
    return True


def install() -> list[str]:
    notes = []
    if _hook_compile_ops():
        notes.append("compile_ops wrapped: new ops are marked arg_checked at definition")
    marked = _sweep_loaded()
    notes.append(f"{len(marked)} already-imported aiter callable(s) marked")
    return notes
