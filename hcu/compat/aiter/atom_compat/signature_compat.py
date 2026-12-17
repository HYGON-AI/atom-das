# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Absorb parameter drift between ATOM and aiter-das.

Upstream ATOM ``0a313c5b7`` was written against a newer aiter than aiter-das
pins, so a handful of calls carry a keyword the installed aiter does not know.
Unhandled, they fail at the first invocation with ``TypeError`` -- inside a
Dynamo fake-tensor run, several frames away from the call site.

Each entry below names a keyword *and the value that means "do nothing"*.
The keyword is dropped only when the caller asked for exactly that value; any
other value raises ``NotImplementedError`` naming the op, because silently
ignoring it would change the numbers.

Found so far:

* ``ensure_model_parallel_initialized(..., device_communicators=True)`` --
  builds the device-level communicators, which is what aiter-das does anyway.
* ``rmsnorm2d_fwd*(..., use_model_sensitive_rmsnorm=0)`` -- an opt-in RMSNorm
  variant; aiter-das has no equivalent. ``ATOM_USE_MODEL_SENSITIVE_RMSNORM``
  defaults to 0, so the safe value is always the one ATOM sends here.

The wrapper is signature-driven: if aiter-das grows a parameter later, the
check sees it and leaves the real function alone.
"""

from __future__ import annotations

import functools
import inspect

# (module path, function name, {keyword: value that means "no effect"})
_RULES = (
    (
        "aiter.dist.parallel_state",
        "ensure_model_parallel_initialized",
        {"device_communicators": True},
    ),
    ("aiter", "rmsnorm2d_fwd", {"use_model_sensitive_rmsnorm": 0}),
    ("aiter", "rmsnorm2d_fwd_with_add", {"use_model_sensitive_rmsnorm": 0}),
    ("aiter", "rmsnorm2d_fwd_with_smoothquant", {"use_model_sensitive_rmsnorm": 0}),
    (
        "aiter",
        "rmsnorm2d_fwd_with_dynamicquant",
        {"use_model_sensitive_rmsnorm": 0},
    ),
    # TP > 1 only. ATOM names the fused communicator-arithmetic FP8 path;
    # aiter-das spells the same switch `open_fp8_quant`. Forward both values.
    (
        "aiter.dist.parallel_state",
        "GroupCoordinator.all_reduce",
        {"ca_fp8_quant": False},
    ),
)


def _accepts(func, name: str) -> bool:
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):  # builtins / opaque callables
        return True


def _adapt(func, safe: dict):
    unsupported = {k: v for k, v in safe.items() if not _accepts(func, k)}
    if not unsupported:
        return None

    # Older releases expose the same FP8 option under a different name.
    rename_fp8 = "ca_fp8_quant" in unsupported and _accepts(func, "open_fp8_quant")

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        for name, safe_value in unsupported.items():
            if name not in kwargs:
                continue
            sent = kwargs.pop(name)
            if rename_fp8 and name == "ca_fp8_quant":
                if sent is not None:
                    bound = inspect.signature(func).bind(*args, **kwargs)
                    if bound.arguments.get("open_fp8_quant") and not sent:
                        raise ValueError("inconsistent all-reduce FP8 options")
                    bound.arguments["open_fp8_quant"] = sent
                    return func(*bound.args, **bound.kwargs)
                continue
            if sent != safe_value:
                raise NotImplementedError(
                    f"{func.__name__}: {name}={sent!r} is not available; "
                    f"aiter-das only supports the default {safe_value!r}. "
                    "Port the variant before asking for it."
                )
        return func(*args, **kwargs)

    wrapper.__atom_compat_absorbed__ = tuple(unsupported)
    return wrapper


def _resolve(mod, dotted: str):
    """(owner, attr, value) for ``name`` or ``Class.method``."""
    owner = mod
    parts = dotted.split(".")
    for part in parts[:-1]:
        owner = getattr(owner, part)
    attr = parts[-1]
    return owner, attr, getattr(owner, attr)


def install() -> list[str]:
    import importlib

    notes = []
    for mod_path, fn_name, safe in _RULES:
        try:
            mod = importlib.import_module(mod_path)
            owner, attr, func = _resolve(mod, fn_name)
        except (ImportError, AttributeError) as exc:
            notes.append(f"skipped {mod_path}.{fn_name}: {exc}")
            continue
        if getattr(func, "__atom_compat_absorbed__", None):
            continue  # already wrapped by an earlier install()
        wrapped = _adapt(func, safe)
        if wrapped is None:
            continue
        setattr(owner, attr, wrapped)
        notes.append(f"{mod_path}.{fn_name}: absorbing {', '.join(wrapped.__atom_compat_absorbed__)}")
    return notes
