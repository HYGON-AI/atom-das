#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Install (or remove) the startup hook that injects the adapter into every
# interpreter of this environment.
#
# A .pth file covers all ATOM launches, including spawned EngineCore
# processes. For a shared environment use the dedicated Qwen4 launchers.
# For the original strategy see docs/decisions/0002-compat-strategy.md.
#
# The .pth imports a small module next to it rather than naming this directory
# directly, because a `.pth` line is one statement: `import bootstrap` would
# load bootstrap.py and never call install(). The boot module also avoids
# depending on `bootstrap` resolving to the right file when something else on
# sys.path has that name.
#
#   scripts/install_hook.sh              # into the running python's site-packages
#   scripts/install_hook.sh <dir>        # into <dir>
#   scripts/install_hook.sh --remove [dir]
set -euo pipefail

hcu="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pth_name="atom_hcu_boot.pth"
mod_name="atom_hcu_boot.py"

remove=0
if [[ "${1:-}" == "--remove" ]]; then
  remove=1
  shift
fi
site="${1:-$(python -c 'import site; print(site.getsitepackages()[0])')}"
pth="$site/$pth_name"
mod="$site/$mod_name"

if (( remove )); then
  rm -f "$pth" "$mod"
  echo "removed $pth and $mod"
  exit 0
fi

if [[ ! -d "$site" ]]; then
  echo "no such site-packages directory: $site" >&2
  exit 1
fi

cat > "$mod" <<PY
"""Startup hook for the atom-das HCU adapter; written by hcu/scripts/install_hook.sh."""
import sys

HCU = ${hcu@Q}
if HCU not in sys.path:
    sys.path.insert(0, HCU)

import bootstrap  # noqa: E402

bootstrap.install()
PY

printf '# atom-das HCU adapter; remove with: %s --remove\nimport %s\n' \
  "$0" "${mod_name%.py}" > "$pth"

echo "installed $pth and $mod"
