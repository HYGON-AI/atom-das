# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""FlyDSL GDN kernels: the capability probe answers "no", calls refuse.

``atom/model_ops/fla_ops/gdn_flydsl.py`` imports four names from the two
``aiter.ops.flydsl.linear_attention*`` modules. None of them exist in
aiter-das, so the catch-all finder handed back a refusal callable -- and
``prefill_supported`` calls ``gdn_prepare_flydsl_supported`` as the last
conjunct of a *question*, not as work. It got an exception instead of an
answer, and the ModelRunner died on the first request.

The question has a true answer: this target runs no FlyDSL kernel, so
``gdn_prepare_flydsl_supported`` returns False and ATOM takes its own Triton
GDN path. The three real kernels refuse by name, so if a future policy decides
to call one anyway, it says so instead of returning a wrong tensor.
"""

from __future__ import annotations

__all__ = [
    "gdn_prepare_flydsl_supported",
    "gdn_prepare_fwd_flydsl",
    "chunk_gated_delta_rule_fwd_h_flydsl_opt",
    "flydsl_gdr_decode",
]


def gdn_prepare_flydsl_supported(*args, **kwargs) -> bool:
    """Always False: no FlyDSL on HCU, so the Triton GDN path is the one to run."""
    return False


def _refuse(name: str):
    def _f(*args, **kwargs):
        raise NotImplementedError(
            f"aiter.ops.flydsl.{name}: the FlyDSL GDN kernels are not shipped by "
            "aiter-das. ATOM's Triton GDN path is the HCU one; reaching this "
            "call means the policy selected FlyDSL despite the probe."
        )

    _f.__name__ = name
    return _f


gdn_prepare_fwd_flydsl = _refuse("gdn_prepare_fwd_flydsl")
chunk_gated_delta_rule_fwd_h_flydsl_opt = _refuse(
    "chunk_gated_delta_rule_fwd_h_flydsl_opt"
)
flydsl_gdr_decode = _refuse("flydsl_gdr_decode")
