# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from aiter-das at 342b104:
#   aiter/ops/topk.py
#   aiter/ops/moe_op.py
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""ATOM selection contracts absent from stock aiter-das."""

import torch
from aiter.ops.topk_per_row import top_k_per_row_decode as _legacy_decode


def top_k_per_row_prefill(
    logits,
    rowStarts,
    rowEnds,
    indices,
    values=None,
    numRows=None,
    stride0=None,
    stride1=None,
    k=None,
    stable=True,
):
    """Select within [start, end), padding short windows with (-1, 0).

    Ties always prefer lower absolute indices, even when stability is optional.
    Strides describe the supplied view. Logits must be free of NaNs.
    """
    from adapter.aiter_adapter.window_topk import window_topk

    if logits.ndim != 2 or indices.ndim != 2 or indices.dtype != torch.int32:
        raise ValueError("expected matrix logits and int32 matrix indices")
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("unsupported logits dtype")
    rows = logits.size(0) if numRows is None else numRows
    k = indices.size(1) if k is None else k
    if not 0 <= rows <= min(
        logits.size(0), indices.size(0)
    ) or not 0 <= k <= indices.size(1):
        raise ValueError("row count or k exceeds buffer capacity")
    for dim, stride in enumerate((stride0, stride1)):
        if stride is not None and stride != logits.stride(dim):
            raise ValueError("stride does not match logits")
    for bound in (rowStarts, rowEnds):
        if (
            bound.ndim != 1
            or bound.numel() < rows
            or bound.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("expected one integer bound per row")
    if values is not None and (
        values.shape != indices.shape or not values.is_floating_point()
    ):
        raise ValueError("values must be floating point with the indices shape")
    if any(
        t.device != logits.device
        for t in (indices, rowStarts, rowEnds, values)
        if t is not None
    ):
        raise ValueError("all tensors must share a device")
    window_topk(logits, rowStarts, rowEnds, indices, values, rows, k)


def topk_select(
    logits,
    k,
    dim=-1,
    tie="high",
    *,
    output_idx=None,
    sorted=True,
    return_value=True,
    end=None,
):
    """Return values and int32 IDs, preferring low/high indices on ties.

    The result is ordered even when sorted=False. An optional per-row end
    limits two-dimensional greedy draft selection to a prefix.
    """
    if tie not in ("low", "high") or not 0 <= k <= logits.size(dim):
        raise ValueError("invalid tie policy or k")
    if end is not None:
        if logits.ndim != 2 or dim not in (1, -1) or tie != "low" or k != 1:
            raise NotImplementedError("end requires row-wise low-tie greedy selection")
        if end.numel() != logits.size(0) or end.device != logits.device:
            raise ValueError("expected one end per row on the logits device")
        end = end.reshape(-1, 1)
        logits = logits.masked_fill(
            torch.arange(logits.size(1), device=logits.device) >= end, -torch.inf
        )
    scores = logits if tie == "low" else logits.flip((dim,))
    if k == 1:
        values, ids = scores.max(dim=dim, keepdim=True)
        if end is not None:
            ids.masked_fill_(end <= 0, -1)
    else:
        ids = scores.argsort(dim=dim, descending=True, stable=True).narrow(dim, 0, k)
        values = scores.gather(dim, ids) if return_value else None
    if tie == "high":
        ids = logits.size(dim) - 1 - ids
    if output_idx is not None:
        if (
            output_idx.shape != ids.shape
            or output_idx.device != ids.device
            or output_idx.dtype != torch.int32
        ):
            raise ValueError(
                "output_idx must be int32 on the same device with the top-k shape"
            )
        ids = output_idx.copy_(ids)
    else:
        ids = ids.int()
    return values if return_value else None, ids


def top_k_per_row_decode(
    logits,
    next_n,
    seqLens,
    indices,
    numRows,
    stride0,
    stride1,
    k=None,
    *,
    stable=None,
    values=None,
    row_starts=None,
    plane_width=None,
):
    """Select visible columns for expanded decode rows, lowest id wins ties.

    Stable sparse attention consumes the winners in ascending column order,
    unlike QSA prefill's score order. Packed offsets are in elements and
    returned columns are relative to the row. Preserve the old 2048 ABI.
    """
    if indices.ndim != 2:
        raise ValueError("expected a matrix of indices")
    packed = row_starts is not None
    if (
        k is None
        and stable is None
        and values is None
        and not packed
        and plane_width is None
        and indices.shape[-1] == 2048
    ):
        return _legacy_decode(
            logits, next_n, seqLens, indices, numRows, stride0, stride1
        )
    rows = numRows
    k = indices.size(1) if k is None else k
    if (
        indices.dtype != torch.int32
        or not 0 <= rows <= indices.size(0)
        or not 0 <= k <= indices.size(1)
        or next_n < 1
        or rows % next_n
    ):
        raise ValueError("invalid output, expanded row count or k")
    if values is not None and (
        values.shape != indices.shape or not values.is_floating_point()
    ):
        raise ValueError("values must be floating point and match indices")
    if any(
        t.device != logits.device
        for t in (seqLens, row_starts, indices, values)
        if t is not None
    ):
        raise ValueError("decode tensors must share a device")
    if (
        seqLens.ndim != 1
        or seqLens.numel() < rows // next_n
        or seqLens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected an integer sequence length per request")
    if packed:
        if (
            logits.ndim != 1
            or stride0 != 0
            or stride1 != 1
            or not logits.is_contiguous()
            or row_starts.ndim != 1
            or row_starts.numel() < rows
            or row_starts.dtype not in (torch.int32, torch.int64)
            or plane_width is None
            or plane_width < 1
        ):
            raise ValueError(
                "packed decode requires flat scores, offsets and plane width"
            )
        width = plane_width
    else:
        if (
            logits.ndim != 2
            or logits.size(0) < rows
            or plane_width is not None
            or logits.stride() != (stride0, stride1)
        ):
            raise ValueError("dense decode needs the matrix's actual strides")
        width = logits.size(1)
    if not rows or not k:
        return
    ends = seqLens[: rows // next_n].long()
    if next_n > 1:
        offsets = torch.arange(1 - next_n, 1, device=logits.device)
        ends = (ends[:, None] + offsets).flatten()
    chunk = max(1, (1 << 21) // max(width, 1)) if packed else rows
    for start in range(0, rows, chunk):
        sl = slice(start, min(start + chunk, rows))
        end = ends[sl].clamp(0, width)
        if packed:
            base = row_starts[sl].long()
            end = torch.minimum(end, (logits.numel() - base).clamp_min(0))
            end = torch.where(base < 0, 0, end)
            cols = torch.arange(width, device=logits.device)
            pos = torch.where(cols < end[:, None], base[:, None] + cols, 0)
            x = logits[pos] if logits.numel() else logits.new_zeros(pos.shape)
        else:
            x = logits[sl]
        out = indices[sl, :k]
        scores = None if values is None else values[sl, :k]
        top_k_per_row_prefill(x, torch.zeros_like(end), end, out, scores)
        if stable:
            ordered, perm = out.masked_fill(out < 0, width).sort(dim=1)
            out.copy_(ordered.masked_fill(ordered == width, -1))
            if scores is not None:
                scores.copy_(scores.gather(1, perm))
        if scores is not None:
            scores.masked_fill_(out < 0, -torch.inf)


def topk_gating(
    topk_weights,
    topk_ids,
    gating_output,
    correction_bias,
    renormalize,
    routed_scaling_factor=1.0,
    *,
    score_func="sigmoid",
    num_valid_rows=None,
):
    """Select by score plus bias, then normalize and scale unbiased scores."""
    from adapter.aiter_adapter.moe.expert_routing import route

    if score_func not in ("sigmoid", "sqrtsoftplus"):
        raise ValueError("expected sigmoid or sqrtsoftplus")
    route(topk_weights, topk_ids, None, gating_output, num_valid_rows,
          renormalize, 1 if score_func == "sigmoid" else 2,
          bias=correction_bias, scale=routed_scaling_factor)


def topk_per_row_prefill(logits, row_starts, row_ends, *, return_values=False):
    """Allocate outputs for the legacy 2048-column ATOM selection ABI."""
    shape = (logits.size(0), 2048)
    indices = torch.empty(shape, dtype=torch.int32, device=logits.device)
    values = logits.new_empty(shape) if return_values else None
    top_k_per_row_prefill(logits, row_starts, row_ends, indices, values)
    return indices, values
