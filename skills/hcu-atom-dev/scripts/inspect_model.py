# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Locate a candidate ATOM language model from a local checkpoint without imports."""

import argparse
import ast
import json
import os
from pathlib import Path


def read_table(source, name):
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            table = ast.literal_eval(node.value)
            if isinstance(table, dict):
                return table
    raise ValueError(f"Check {name} in {source} manually")


def inspect_model(model, root):
    cfg = json.loads((model / "config.json").read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise TypeError("Expected an object in config.json")
    keys = (
        "model_type",
        "architectures",
        "dtype",
        "torch_dtype",
        "quantization_config",
        "compression_config",
    )
    info = {"atom_root": str(root), "model": str(model)}
    for name, part in (
        ("root", cfg),
        ("text", cfg.get("text_config")),
        ("vision", cfg.get("vision_config")),
    ):
        if isinstance(part, dict):
            info[name] = {k: part[k] for k in keys if k in part}

    archs = cfg.get("architectures")
    if not isinstance(archs, list) or not archs or not isinstance(archs[0], str):
        raise ValueError("Check the resolved hf_config.architectures in the runtime")
    aliases = read_table(root / "atom/config.py", "ARCH_ALIASES")
    models = read_table(root / "atom/models/registry.py", "support_model_arch_dict")
    arch = aliases.get(archs[0], archs[0])
    target = models.get(arch)
    if target is not None and (not isinstance(target, str) or "." not in target):
        raise ValueError(f"Expected a dotted model class for {arch}")
    info["architecture"] = arch
    info["candidate"] = target
    info["module"] = target.rsplit(".", 1)[0] if target else None
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Directory containing config.json")
    parser.add_argument(
        "--atom-root",
        type=Path,
        default=os.environ.get("ATOM_ROOT") or Path(__file__).resolve().parents[3],
        help="ATOM checkout (default: ATOM_ROOT or the repository containing this tool)",
    )
    args = parser.parse_args()
    try:
        result = inspect_model(
            args.model.expanduser().resolve(), args.atom_root.expanduser().resolve()
        )
    except (OSError, SyntaxError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["candidate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
