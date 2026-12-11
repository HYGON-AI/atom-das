# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Atom-side adaptations (upstream ATOM ↔ this toolchain).

Separate from ``aiter_adapter`` because the subject differs: these are places
where ATOM's own code meets a newer Triton/HCU runtime than it was written
against. Same rules -- additive, documented, removable.

Nothing here imports ``atom`` at bootstrap: patches are applied by a
post-import hook, so an interpreter that never loads ATOM pays nothing.
"""

from __future__ import annotations
