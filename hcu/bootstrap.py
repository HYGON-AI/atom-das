# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Inject the compat shims before anything imports ATOM.

ATOM binds ``aiter`` names at module import time (228 files do it at top
level), so the injection has to happen before the first ``import atom``. Run
this from a ``.pth`` file, or import it at the top of the entrypoint.

Design rules:

* additive registry -- existing names stay in place. Separate compatibility
  adapters check signatures before wrapping older interfaces.
* no ``sys.modules['aiter']`` replacement -- that breaks ``isinstance`` across
  modules and hides the real module from a debugger;
* observable -- ``aiter.__atom_compat_added__`` lists what was actually injected.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys

_INJECTED_ATTRS: list[str] = []
_INJECTED_MODULES: list[str] = []
_INJECTED_SUBATTRS: list[str] = []
_DONE = False


def _install_attrs() -> None:
    import aiter
    from compat.aiter.atom_compat import REGISTRY

    for name, obj in REGISTRY.items():
        if hasattr(aiter, name):
            continue
        setattr(aiter, name, obj)
        _INJECTED_ATTRS.append(name)


def _install_submodules() -> None:
    import aiter
    from compat.aiter.atom_compat import SUBMODULES

    for short, target in SUBMODULES.items():
        full = f"aiter.{short}"
        if full in sys.modules or hasattr(aiter, short):
            continue
        if (
            short in (
                "ops.fused_qk_rmsnorm_group_quant",
                "ops.triton._triton_kernels.attention.mla",
            )
            and importlib.util.find_spec(full) is not None
        ):
            continue
        mod = importlib.import_module(target)
        sys.modules[full] = mod
        # make `import aiter.ops.flydsl.moe_common` work when the parent is a
        # real package: set the leaf as an attribute of its parent too.
        parent_name, _, leaf = full.rpartition(".")
        try:
            parent = importlib.import_module(parent_name)
            if not hasattr(parent, leaf):
                setattr(parent, leaf, mod)
        except ImportError:
            pass
        _INJECTED_MODULES.append(full)


def _install_module_attrs() -> None:
    from compat.aiter.atom_compat import MODULE_ATTRS

    for mod_path, table in MODULE_ATTRS.items():
        try:
            mod = importlib.import_module(mod_path)
        except ImportError:
            continue
        for name, obj in table.items():
            if hasattr(mod, name):
                continue
            setattr(mod, name, obj)
            _INJECTED_SUBATTRS.append(f"{mod_path}.{name}")


def install(force: bool = False) -> dict[str, list[str]]:
    """Idempotent: safe to call from every entrypoint."""
    global _DONE
    if _DONE and not force:
        return _summary()

    _install_attrs()
    _install_submodules()
    _install_module_attrs()

    from compat.aiter.atom_compat import (
        attention_adapter,
        dtype_override,
        finder,
        jit_compat,
        signature_compat,
        topk_adapter,
        torch_compat,
        tuned_gemm_compat,
    )

    overrides = dtype_override.install()
    torch_fixes = torch_compat.install()
    sig_fixes = signature_compat.install()
    attn_fixes = attention_adapter.install()
    topk_fixes = topk_adapter.install()

    from adapter.atom_adapter import h2d, moe_layout, qsa_split, qwen4_batch, qwen4_w8a8

    h2d_fixes = h2d.install()
    moe_fixes = moe_layout.install()
    qsa_fixes = qsa_split.install()
    qwen4_batch_fixes = qwen4_batch.install()
    qwen4_w8a8_fixes = qwen4_w8a8.install()
    jit_fixes = jit_compat.install()
    gemm_fixes = tuned_gemm_compat.install()
    finder_added = finder.install()

    import aiter

    summary = _summary()
    summary["upstream"] = _upstream()
    summary["overrides"] = overrides
    summary["torch_fixes"] = torch_fixes
    summary["signature"] = sig_fixes
    summary["attention"] = attn_fixes
    summary["topk"] = topk_fixes
    summary["atom_h2d"] = h2d_fixes
    summary["atom_moe"] = moe_fixes
    summary["atom_qsa"] = qsa_fixes
    summary["atom_qwen4_batch"] = qwen4_batch_fixes
    summary["atom_qwen4_w8a8"] = qwen4_w8a8_fixes
    summary["jit"] = jit_fixes
    summary["tuned_gemm"] = gemm_fixes
    summary["finder"] = [str(finder_added)]
    aiter.__atom_compat_added__ = summary
    _DONE = True
    return summary


def _upstream() -> list[str]:
    """Report which ATOM checkout is running. Never raises.

    Importing this module must not fail because a checkout moved: the hook runs
    in every interpreter in the container, including ones that will never load
    ATOM. Use ``python scripts/upstream.py`` to make the check fail loudly.
    """
    try:
        from scripts import upstream

        ok, message = upstream.check()
        return [("" if ok else "WARNING: ") + message]
    except Exception as exc:  # noqa: BLE001  # pragma: no cover
        return [f"upstream check skipped: {exc}"]


def _summary() -> dict[str, list[str]]:
    return {
        "attrs": list(_INJECTED_ATTRS),
        "modules": list(_INJECTED_MODULES),
        "subattrs": list(_INJECTED_SUBATTRS),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(install(), indent=2))
