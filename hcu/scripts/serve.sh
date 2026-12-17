#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Launch the ATOM tree in this repository against the HCU adapter layer.
#
# The upstream tree lives at the repository root (this script is in
# <repo>/hcu/scripts), so the default ATOM_ROOT is that root. `ATOM_ROOT` still
# overrides it, which is what makes an out-of-tree or newer ATOM usable without
# touching this checkout; scripts/upstream.py reports which one is running and
# whether it is the pinned commit.
set -euo pipefail

hcu="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_root="$(cd "$hcu/.." && pwd)"
export ATOM_ROOT="${ATOM_ROOT:-$repo_root}"

python "$hcu/scripts/upstream.py" >&2 || true

export PYTHONPATH="$hcu:$ATOM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${ATOM_HCU_QWEN4_W8A8:-0}" == 1 ]]; then
  export PYTHONPATH="$hcu/scripts/standalone:$PYTHONPATH"
fi
exec python -m atom.entrypoints.openai_server "$@"
