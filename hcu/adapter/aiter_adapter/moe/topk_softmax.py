# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""``aiter.topk_softmax`` with the routing arguments ATOM passes.

aiter-das declares the five-argument form::

    topk_softmax(topk_weights, topk_indices, token_expert_indices,
                 gating_output, need_renorm)

Upstream aiter, which ATOM pins, appended three more::

    ... , num_fused_shared_experts, fused_shared_experts_scoring_func,
        num_valid_rows

Those are not inert. ``num_fused_shared_experts`` tells the kernel the last N
columns of ``gating_output`` are shared-expert logits: they are sigmoid-scored
into ``topk_weights[:, K:]`` and excluded from the top-k, and ATOM allocates the
weight buffer wide enough for that (``topk_meta_rows``). ``num_valid_rows``
marks the CUDA-graph padding rows, which must come out zeroed rather than
routed. Dropping any of them would change which experts receive the tokens --
which is why ``signature_compat`` is the wrong place for this and the fix is a
router here.

**No new kernel.** ATOM already ships the extended semantics in
``atom.model_ops.triton_topk_softmax`` -- one Triton program per token, and by
its own docstring bit-identical to AITER apart from rows containing NaN logits.
So this module only decides which implementation runs:

* the plain call (no shared experts, no row bound) stays on aiter-das' own
  kernel, untouched;
* the extended call goes to ATOM's Triton kernel.

``token_expert_indices`` is the one output the Triton path does not produce.
ATOM allocates it with ``torch.empty`` and never reads it; it is zeroed here so
that the buffer is at least deterministic if something ever does.
"""

from __future__ import annotations

import torch

__all__ = ["topk_softmax", "set_original"]

#: The `aiter.ops.moe_op.topk_softmax` this module wraps. Set by the installer,
#: never looked up here: by the time a call runs, that module attribute is this
#: very function, and importing it again would recurse instead of delegating.
_original = None


def set_original(func) -> None:
    """Hand the wrapper the function it delegates the plain call to."""
    global _original
    _original = func

#: Scoring function the Triton kernel implements for the fused shared columns.
_SIGMOID = "sigmoid"


def _check(topk_weights, topk_ids, token_expert_indices, gating_output, extra):
    if gating_output.ndim != 2:
        raise NotImplementedError(
            f"aiter.topk_softmax: gating_output must be [tokens, experts], got "
            f"{tuple(gating_output.shape)}"
        )
    rows, experts = gating_output.shape
    if topk_weights.shape[0] != rows or topk_ids.shape[0] != rows:
        raise NotImplementedError(
            "aiter.topk_softmax: weights/ids must have one row per token "
            f"({rows}), got {topk_weights.shape[0]} and {topk_ids.shape[0]}"
        )
    if topk_ids.dtype != torch.int32 or topk_weights.dtype != torch.float32:
        raise NotImplementedError(
            "aiter.topk_softmax: ids must be int32 and weights float32, got "
            f"{topk_ids.dtype} and {topk_weights.dtype}"
        )
    k = topk_ids.shape[1]
    shared = extra["num_fused_shared_experts"]
    if k > experts - shared:
        raise NotImplementedError(
            f"aiter.topk_softmax: k={k} exceeds the {experts - shared} routed "
            f"experts ({experts} columns minus {shared} fused shared)"
        )
    if topk_weights.shape[1] < k + shared:
        raise NotImplementedError(
            "aiter.topk_softmax: topk_weights needs "
            f"{k + shared} columns ({k} routed + {shared} shared), got "
            f"{topk_weights.shape[1]}; the shared scores would be written out "
            "of bounds"
        )
    if token_expert_indices is not None and token_expert_indices.shape[0] < rows:
        raise NotImplementedError(
            "aiter.topk_softmax: token_expert_indices must cover every token"
        )


def topk_softmax(
    topk_weights,
    topk_ids,
    token_expert_indices,
    gating_output,
    need_renorm,
    num_fused_shared_experts: int = 0,
    fused_shared_experts_scoring_func: str | None = "",
    num_valid_rows: torch.Tensor | None = None,
):
    """``aiter.topk_softmax`` extended with ATOM's routing arguments."""
    scoring = fused_shared_experts_scoring_func
    if scoring is None:
        scoring = ""
    if int(num_fused_shared_experts) == 0:
        scoring = ""

    if scoring and scoring != _SIGMOID:
        raise NotImplementedError(
            "aiter.topk_softmax: fused shared experts scored with "
            f"{scoring!r}; the Triton kernel only implements sigmoid. Port the "
            f"scoring function before running a model that asks for {scoring!r}."
        )

    plain = int(num_fused_shared_experts) == 0 and num_valid_rows is None
    if plain:
        if _original is None:
            raise RuntimeError(
                "aiter.topk_softmax: the plain path has no kernel to delegate "
                "to -- hcu was imported without the installer "
                "calling set_original()."
            )
        return _original(
            topk_weights,
            topk_ids,
            token_expert_indices,
            gating_output,
            need_renorm,
        )

    _check(
        topk_weights,
        topk_ids,
        token_expert_indices,
        gating_output,
        {
            "num_fused_shared_experts": int(num_fused_shared_experts),
        },
    )
    from atom.model_ops.triton_topk_softmax import triton_topk_softmax

    triton_topk_softmax(
        topk_weights,
        topk_ids,
        gating_output,
        int(num_fused_shared_experts),
        num_valid_rows,
        renormalize=bool(need_renorm),
    )
    if token_expert_indices is not None:
        # Not an output of the Triton kernel; see the module docstring.
        token_expert_indices.zero_()
