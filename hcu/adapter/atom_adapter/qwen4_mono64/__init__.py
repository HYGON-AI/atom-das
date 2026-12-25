# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4 W8A8 verification and draft decode on a cooperative 64-CTA gfx938 grid."""

# 16 tokens per page. Only the JIT specialization has the long-context
# selection workspace. Older prebuilt code objects keep the original ABI.
SHORT_PAGES = 512
LONG_PAGES = 16384
QSA_BYTES = 536608
CANDIDATE_KEYS = 64 * 512


def max_qsa_pages(library):
    return LONG_PAGES if library == "flydsl" else SHORT_PAGES
