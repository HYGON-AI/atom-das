# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""`aiter` top-k helpers ATOM imports from the package root."""

from __future__ import annotations

import torch


def topk_select(
    logits: torch.Tensor,
    k: int,
    dim: int = -1,
    tie: str = "high",
    *,
    output_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.topk`` with ATOM's tie-break contract.

    ATOM uses ``tie="low"`` for greedy target selection: when two logits are
    equal the *smaller index* must win, so the choice is reproducible across
    runs. ``torch.topk`` documents no tie order, and the HIP path has been
    observed to hand back the larger index first, so ties are resolved
    explicitly here rather than trusted to the backend.

    Greedy token IDs must match the int32 MTP input buffer. A captured
    draft head can supply its own output storage via ``output_idx``.
    """
    if tie not in ("high", "low"):
        raise ValueError(f"tie must be 'high' or 'low', got {tie!r}")

    if tie == "low" and k == 1:
        values, indices = logits.max(dim=dim, keepdim=True)
        if output_idx is None:
            return values, indices.to(torch.int32)
    elif tie == "low":
        # Stable order across the entire axis also resolves ties at the cutoff.
        order = torch.argsort(logits, dim=dim, descending=True, stable=True)
        indices = order.narrow(dim, 0, k)
        values = logits.gather(dim, indices)
    else:
        values, indices = torch.topk(logits, k, dim=dim, largest=True, sorted=True)

    if output_idx is not None:
        if output_idx.shape != indices.shape:
            raise ValueError("output_idx must match the top-k index shape")
        indices = output_idx.copy_(indices)
    return values, indices


def topk_gating(
    scores: torch.Tensor,
    topk: int,
    renormalize: bool = True,
    *,
    need_renorm: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k routing weights + expert ids for MoE gating.

    ATOM's MoE calls ``topk_gating(scores, topk, renormalize)`` and expects the
    weights already normalised over the selected experts. aiter-das exposes
    grouped variants (``biased_grouped_topk``) but no plain one.
    """
    if need_renorm is not None:
        renormalize = need_renorm

    weights, ids = torch.topk(scores, topk, dim=-1, largest=True, sorted=True)
    weights = weights.float()
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return weights, ids
