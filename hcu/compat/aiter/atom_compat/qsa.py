# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""``aiter.ops.qsa``: the FlyDSL QSA attention probes, answered "not here".

``atom/model_ops/qwen4_exp/qsa_attention.py`` imports three names from this
module at import time. aiter-das ships none of them, so the catch-all finder
turned each into a refusal callable -- and the layer *asks* rather than calls:
``flydsl_fallback_reason`` reads ``qsa_sparse_prefill_widths()`` to decide
whether this GPU can run aiter's FlyDSL QSA prefill, and got an exception
instead of an answer, killing the ModelRunner on the first request.

The honest answers on a target with no FlyDSL kernel:

* ``qsa_sparse_prefill_widths()`` -> empty. ATOM reads a falsy result as
  "aiter's FlyDSL QSA prefill does not run on this GPU" and keeps its own
  kernel, and an empty tuple also means nothing is ever indexed with ``[-1]``
  on the fallback path.
* ``qsa_sparse_prefill_supports_selection(...)`` -> False, the same statement
  per (rows, width).
* ``qsa_sparse_prefill`` refuses by name: reaching it would mean a caller
  ignored both answers above.
"""

from __future__ import annotations

__all__ = [
    "qsa_sparse_prefill",
    "qsa_sparse_prefill_supports_selection",
    "qsa_sparse_prefill_widths",
]


def qsa_sparse_prefill_widths() -> tuple:
    """No selection widths: the FlyDSL QSA prefill kernel is not on this target."""
    return ()


def qsa_sparse_prefill_supports_selection(*args, **kwargs) -> bool:
    """Always False, for the same reason as :func:`qsa_sparse_prefill_widths`."""
    return False


def qsa_sparse_prefill(*args, **kwargs):
    raise NotImplementedError(
        "aiter.ops.qsa.qsa_sparse_prefill: the FlyDSL QSA prefill kernel is not "
        "shipped by aiter-das. ATOM's own QSA kernel is the HCU path; reaching "
        "this call means the capability answers above were overridden."
    )
