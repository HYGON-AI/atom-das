#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Import every atom module and report what fails.

`--baseline` writes a stable, diffable list to stdout (no timings) so two runs
across an upstream bump can be compared with `diff`.
"""
import argparse
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
#: The ATOM tree this repository ships at its root (hcu/scripts -> repo root).
DEFAULT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def collect(root):
    mods = []
    for dirpath, _, files in os.walk(os.path.join(root, "atom")):
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            rel = os.path.relpath(os.path.join(dirpath, f), root)
            mod = rel[:-3].replace(os.sep, ".")
            if mod.endswith(".__init__"):
                mod = mod[: -len(".__init__")]
            mods.append(mod)
    return sorted(set(mods))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--only", default=None, help="substring filter")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    sys.path.insert(0, root)

    mods = collect(root)
    if args.only:
        mods = [m for m in mods if args.only in m]

    failures = []
    for mod in mods:
        try:
            importlib.import_module(mod)
        except BaseException as exc:  # noqa: BLE001 - we report everything
            failures.append((mod, type(exc).__name__, str(exc).splitlines()[0][:200]))

    for mod, kind, msg in failures:
        if args.baseline:
            print(f"{mod}\t{kind}\t{msg}")
        else:
            print(f"{kind:26} {mod:62} {msg}")

    print(
        f"\n{len(mods) - len(failures)}/{len(mods)} ok, {len(failures)} failed",
        file=sys.stderr,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
