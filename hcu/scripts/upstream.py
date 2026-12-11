# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Resolve and verify the ATOM checkout this adapter runs against.

The upstream tree lives at the repository root: this repository *is* ATOM plus
the ``hcu/`` layer, so the default is the parent of ``hcu/``. ``ATOM_ROOT``
still overrides it, which keeps an out-of-tree ATOM (another checkout, a
newer upstream) usable without touching this one. Either way the commit is
checked against the pin recorded in ``docs/decisions/0001-upstream-pin.md``.

Verification is a warning by default and an error under
``ATOM_COMPAT_STRICT=1``; a mid-run pin change is a debugging hazard, not a
reason to refuse to start.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

#: The ATOM commit this repository's tree was imported from.
PIN = "0a313c5b7770d07eec91302d0eff091678b5ac3f"

_REPO = Path(__file__).resolve().parent.parent
#: The ATOM tree at the repository root, and the marker recording what it was
#: imported from. The repository's own HEAD says nothing about that: it carries
#: this project's commits on top of the import.
_TREE = _REPO.parent
_MARKER = _TREE / "UPSTREAM"


def default_root() -> Path:
    """``ATOM_ROOT`` if set, else the tree at this repository's root."""
    env = os.environ.get("ATOM_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return _REPO.parent.resolve()


def _read_marker(root: Path) -> str | None:
    """The commit recorded in ``UPSTREAM`` at the tree's root, if there is one."""
    try:
        text = (root / "UPSTREAM").read_text()
    except OSError:
        return None
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key.strip().lower() == "commit" and value.strip():
            return value.strip()
    return None


def _read_head_file(root: Path) -> str | None:
    """HEAD without invoking git: works where git refuses the checkout."""
    git_dir = root / ".git"
    try:
        if git_dir.is_file():  # worktree indirection: "gitdir: <path>"
            git_dir = Path(git_dir.read_text().split(":", 1)[1].strip())
        head = (git_dir / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(" ", 1)[1].strip()
        ref_path = git_dir / ref
        if ref_path.is_file():
            return ref_path.read_text().strip()
        packed = git_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text().splitlines():
                if line.endswith(" " + ref):
                    return line.split(" ", 1)[0]
    except (OSError, IndexError, ValueError):
        return None
    return None


def commit_of(root: Path) -> str | None:
    """HEAD of ``root``, or None when it is not a git checkout.

    ``safe.directory=*`` is scoped to this one invocation: the container runs as
    root against a checkout owned by another uid, and git refuses that as
    "dubious ownership" -- a correct default, but not a reason for a pin check
    to fail. Reading ``.git`` directly is the fallback for an image without git.
    """
    try:
        out = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return _read_head_file(root)


def status(root: Path | None = None) -> dict:
    """What is being run, and whether it is the pin."""
    root = (root or default_root()).resolve()
    in_tree = root == _TREE.resolve()
    if in_tree:
        # The root is this repository: its HEAD is our history, not ATOM's, so
        # the answer comes from the marker the import left behind.
        commit = _read_marker(root)
        source = "marker"
    else:
        commit = commit_of(root)
        source = "git"
    return {
        "root": str(root),
        "exists": root.is_dir(),
        "in_tree": in_tree,
        "source": source,
        "commit": commit,
        "pin": PIN,
        "matches": commit is not None and commit.startswith(PIN[:12]),
    }


def check(root: Path | None = None) -> tuple[bool, str]:
    """(ok, message). ``ok`` is False only when it must not be ignored."""
    st = status(root)
    if not st["exists"]:
        return False, (
            f"ATOM_ROOT={st['root']} does not exist. Point it at an ATOM checkout "
            f"at {PIN[:12]}."
        )
    if st["commit"] is None:
        where = "UPSTREAM marker" if st["in_tree"] else "git checkout"
        return True, f"{st['root']} has no readable {where}; pin unverified"
    if st["matches"]:
        return True, f"upstream {st['root']} @ {st['commit'][:12]} (pin)"
    return False, (
        f"upstream {st['root']} is at {st['commit'][:12]}, pin is {PIN[:12]} "
        f"(from its {st['source']}). Re-run scripts/import_probe.py --baseline "
        "after bumping it, and update the UPSTREAM marker when it is in-tree."
    )


def main(argv: list[str]) -> int:
    ok, message = check()
    strict = os.environ.get("ATOM_COMPAT_STRICT")
    stream = sys.stderr if not ok else sys.stdout
    print(("ok: " if ok else "warn: ") + message, file=stream)
    if not ok and strict:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
