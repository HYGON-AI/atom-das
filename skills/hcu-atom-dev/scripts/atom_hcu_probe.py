# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Check ATOM startup in the current interpreter and a fresh spawn worker."""

import argparse
import importlib.util
import json
import multiprocessing
import os
import sys
from pathlib import Path


def _loaded(name):
    module = sys.modules.get(name)
    return vars(module) if module is not None else {}


def _path(value):
    return str(Path(value).resolve()) if value else None


def _check(mode, role, expected_aiter):
    repo = Path(__file__).resolve().parents[3]
    hcu = repo / "hcu"
    root = Path(os.getenv("ATOM_ROOT") or repo).expanduser().resolve()
    atom = importlib.util.find_spec("atom")
    summary = _loaded("aiter").get("__atom_compat_added__")
    sources = {
        "atom": _path(atom.origin if atom else None),
        "aiter": _path(_loaded("aiter").get("__file__")),
        "bootstrap": _path(_loaded("bootstrap").get("__file__")),
        "sitecustomize": _path(_loaded("sitecustomize").get("__file__")),
        "pth_hcu": _path(_loaded("atom_hcu_boot").get("HCU")),
    }
    expected = {
        "atom": root / "atom/__init__.py",
        "bootstrap": hcu / "bootstrap.py",
        "pth_hcu": hcu if mode == "pth" else None,
    }
    if mode != "pth":
        expected["sitecustomize"] = hcu / "scripts" / mode / "sitecustomize.py"
    if expected_aiter:
        expected["aiter"] = expected_aiter
    if mode == "sglang_qwen4":
        bridge = "adapter.atom_adapter.sglang_qwen4"
        sources[bridge] = _path(_loaded(bridge).get("__file__"))
        expected[bridge] = hcu / "adapter/atom_adapter/sglang_qwen4.py"

    errors = [
        f"{name} expected {_path(path)}"
        for name, path in expected.items()
        if sources[name] != _path(path)
    ]
    if mode == "pth" and sources["sitecustomize"] in {
        _path(hcu / "scripts" / name / "sitecustomize.py")
        for name in ("standalone", "sglang_qwen4")
    }:
        errors.append("private startup directory active in pth mode")
    if not sources["aiter"] or not isinstance(summary, dict) or not summary:
        errors.append("missing AITER source or startup summary")
    print(
        json.dumps(
            {
                "role": role,
                "pid": os.getpid(),
                "python": sys.executable,
                "mode": mode,
                "sources": sources,
                "compat": summary,
                "errors": errors,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if errors:
        raise SystemExit(1)
    return sources["aiter"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("standalone", "sglang_qwen4", "pth"))
    parser.add_argument("--aiter-file", help="Expected path to aiter/__init__.py")
    parser.add_argument(
        "--timeout", type=int, default=120, help="Spawn timeout in seconds"
    )
    args = parser.parse_args()
    if __spec__ is None:
        parser.error("use python -m atom_hcu_probe so private startup hooks run")
    aiter = _check(args.mode, "parent", args.aiter_file)
    child = multiprocessing.get_context("spawn").Process(
        target=_check, args=(args.mode, "spawn", aiter)
    )
    child.start()
    child.join(args.timeout)
    if child.is_alive():
        child.kill()
        child.join()
        raise SystemExit("spawn startup timed out")
    if child.exitcode:
        raise SystemExit(f"spawn startup failed (exit {child.exitcode})")


if __name__ == "__main__":
    main()
