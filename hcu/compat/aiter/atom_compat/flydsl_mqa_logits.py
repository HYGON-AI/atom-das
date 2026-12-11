# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""``aiter.ops.flydsl.kernels.mqa_logits``: the layout object, without FlyDSL.

Qwen4's QSA attention imports ``qsa_flydsl_layout`` from that module. Upstream
it is a namespace object carrying ``PAGE_SIZE`` and the FlyDSL kernel entry
point; aiter-das ships no ``mqa_logits.py``, so the catch-all finder handed back
a stub whose *attribute access* is a refusal callable -- and
``qsa_flydsl_layout.PAGE_SIZE`` blew up with
``'function' object has no attribute 'PAGE_SIZE'`` before any kernel ran.

The branch it guards is an optimisation: when the compressed cache is the
FlyDSL page size, ``qsa_paged_mqa_logits_flydsl`` runs; otherwise ATOM falls
through to its own Triton MFMA kernel, which is what HCU should run anyway.
Two requirements follow:

* ``PAGE_SIZE`` must be a value the real page size can never take, so the
  FlyDSL branch is never selected. ``-1`` cannot collide -- a page size is a
  positive row count.
* calling the FlyDSL kernel anyway must be an error, not a silent no-op.
"""

from __future__ import annotations

__all__ = ["qsa_flydsl_layout"]


def _refuse(*args, **kwargs):
    raise NotImplementedError(
        "aiter.ops.flydsl.kernels.mqa_logits.qsa_paged_mqa_logits_flydsl: the "
        "FlyDSL QSA kernel is not shipped by aiter-das. ATOM's Triton MFMA "
        "kernel is the HCU path; reaching this call means the guard around it "
        "was bypassed."
    )


class _QsaFlydslLayout:
    """What ATOM reads off the layout object, with no FlyDSL behind it."""

    #: No real page size is negative, so the FlyDSL branch is never taken.
    PAGE_SIZE = -1

    qsa_paged_mqa_logits_flydsl = staticmethod(_refuse)


qsa_flydsl_layout = _QsaFlydslLayout()


def __getattr__(name: str):
    raise AttributeError(
        f"aiter.ops.flydsl.kernels.mqa_logits: {name!r} is not provided; the "
        "FlyDSL MQA stack is not ported to HCU (hcu supplies only "
        "the layout object ATOM's guard reads)."
    )
