# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""aiter-adapter: the ops ATOM needs that aiter-das does not ship.

Rule for everything in this package:

* **Additive first.** If aiter-das has the symbol, the compat layer does not
  touch it (see ``compat/aiter/atom_compat``).
* **Filled here, in Triton, not by patching aiter-das.** aiter-das is a shared
  library with its own release cadence; a local patch to it is lost on the next
  upgrade and invisible to everyone else. A Triton kernel that lives in this
  repo can be diffed, tested and deleted.
* **Refuse rather than guess.** Every entry declares the feature envelope it
  implements and raises ``NotImplementedError`` outside it. A silently wrong
  attention kernel is the worst failure mode this repo can have.
* **Never shadow a working aiter implementation.** The compat layer installs an
  adapter only when the installed one either is missing or provably cannot do
  what ATOM asks (e.g. no ``shuffled_kv_cache`` parameter).

Layout note: an adapter that implements an op aiter *also* implements must be
checked against it, not against expectations. See ``matrix/``.
"""

from __future__ import annotations

__all__ = ["attention"]
