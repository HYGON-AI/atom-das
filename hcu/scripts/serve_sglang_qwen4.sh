#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Dedicated TP1 Qwen4 W8A8 launch. Keep the startup hook out of other engines.
set -euo pipefail
hcu="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ATOM_ROOT="${ATOM_ROOT:-$(dirname "$hcu")}"
export PYTHONPATH="$hcu/scripts/sglang_qwen4:$hcu:$ATOM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HCU_ADAPTER_HOST=sglang SGLANG_PLUGINS=hcu,atom_sglang
export SGLANG_EXTERNAL_MODEL_PACKAGE=atom.plugin.sglang.models
export ATOM_HCU_QWEN4_W8A8=1 ATOM_HCU_QWEN4_HC4=1 ATOM_HCU_QWEN4_MOE4=1
export ATOM_HCU_QWEN4_SEGMENTS=1 ATOM_HCU_QWEN4_FLYDSL_HEAD=1
export ATOM_HCU_QWEN4_FLYDSL_QSA=1 ATOM_QSA_DRAFT_KV_BF16=1
# Per-step snapshots are the validated default. ReplaySSM is experimental.
export ATOM_ENABLE_REPLAYSSM="${ATOM_ENABLE_REPLAYSSM:-0}"
exec python -m sglang.launch_server "$@"
