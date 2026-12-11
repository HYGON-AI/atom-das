# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""``aiter.ops.topk.top_k_per_row_prefill`` with the row windows it promises.

aiter-das ships the kernel in ``aiter.ops.topk_per_row``, but it is not
re-exported from the ``aiter.ops.topk`` module ATOM imports it from, and its
argument order differs from the one ATOM calls:

======  ==================================  ==============================
slot    ATOM / upstream                     aiter-das
======  ==================================  ==============================
5       ``values`` (optional, None)         ``numRows``
6       ``numRows``                         ``stride0``
7       ``stride0``                         ``stride1``
8       ``stride1``                         ``values``
9       ``k``                               --
--      ``stable``                          --
======  ==================================  ==============================

Positional forwarding would send ``numRows=None`` as the row count and the row
count as a stride, so this wrapper takes ATOM's order and calls the kernel by
its own.

**The kernel ignores ``rowStarts``.** Probed on gfx938, one row, width 4096,
``k = 2048``: with ``(start, end) = (64, 4096)`` it returns 32 column ids below
64; at start 256 it returns 129 below; ``rowEnds`` is honoured (window 1024
yields exactly 1024 ids and 1024 ``-1``). Upstream states the opposite contract
in ``tests/test_indexer_topk_row_window.py`` -- row ``t`` may only select
``[rowStarts[t], rowEnds[t])``, and that window is the *only* thing keeping one
request out of another's committed K. So the fast kernel is used exactly where
it is correct -- every ``rowStarts`` is zero, which is the fresh-prompt batch --
and anything else takes a windowed selection here.

That fallback is PyTorch, not Triton: it is the correctness floor for batching
one resumed chunk with a fresh one. It materialises a ``[rows, width]`` window
mask (chunked so the peak stays bounded), sorts each row, and orders ties by
ascending column id, which is the ``stable=True`` ATOM asks for. A Triton
selector with the same contract is the right shape for prefill throughput;
until then this path is honest about being slow rather than quietly selecting
another request's keys.

The two paths also differ in *order*: aiter's output is unsorted, the fallback
is value-descending. Consumers gather by index, so the set is what matters
(verified equal for windows with zero and non-zero starts); do not assume the
fast path's order if that ever changes.
"""

from __future__ import annotations

import torch

from aiter.ops.topk_per_row import TOPK as _KERNEL_K
from aiter.ops.topk_per_row import top_k_per_row_decode as _decode
from aiter.ops.topk_per_row import top_k_per_row_prefill as _prefill

__all__ = ["top_k_per_row_prefill", "top_k_per_row_decode"]

top_k_per_row_decode = _decode

#: Rows per chunk in the windowed fallback: bounds the mask at CHUNK x width.
_CHUNK_ROWS = 512


def _windows_torch(logits, starts, ends, indices, values, k):
    rows, width = logits.shape
    n = min(k, width)
    cols = torch.arange(width, device=logits.device)
    floor = torch.finfo(logits.dtype).min
    for c0 in range(0, rows, _CHUNK_ROWS):
        part = slice(c0, min(c0 + _CHUNK_ROWS, rows))
        s = starts[part].to(torch.long)
        e = ends[part].to(torch.long)
        inside = (cols >= s[:, None]) & (cols < e[:, None])
        scores = logits[part].masked_fill(~inside, floor)

        top = torch.topk(scores, n, dim=1, largest=True, sorted=True)
        idx, val = top.indices, top.values
        # stable=True: equal scores resolve to the lower column id. Two stable
        # sorts give (value desc, id asc) without a composite key.
        order = torch.argsort(idx, dim=1, stable=True)
        idx, val = idx.gather(1, order), val.gather(1, order)
        order = torch.argsort(val, dim=1, descending=True, stable=True)
        idx, val = idx.gather(1, order), val.gather(1, order)

        keep = inside.gather(1, idx)
        indices[part, :n] = torch.where(keep, idx, -torch.ones_like(idx)).to(torch.int32)
        if n < k:
            indices[part, n:] = -1
        if values is not None:
            values[part, :n] = torch.where(keep, val, torch.zeros_like(val))
            if n < k:
                values[part, n:] = 0.0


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
    """Per-row top-k over ``[rowStarts[i], rowEnds[i])``, ATOM's call order."""
    if not stable:
        raise NotImplementedError(
            "aiter.ops.topk.top_k_per_row_prefill: stable=False; aiter-das has "
            "no tie-breaking switch, so the unstable order cannot be requested."
        )
    k = indices.shape[1] if k is None else int(k)
    rows = logits.shape[0] if numRows is None else int(numRows)
    starts = rowStarts[:rows] if rowStarts.numel() > rows else rowStarts
    contiguous = (logits.stride(1) if stride1 is None else stride1) == 1

    # Which implementation runs cannot depend on `rowStarts` while a graph is
    # being captured: the answer would be baked into the graph, and a later
    # replay with offset starts would silently read the wrong columns.
    # `is_current_stream_capturing` is a host-side query, so asking it is
    # capture-safe; `.item()` -- how the starts are inspected -- is not.
    if torch.cuda.is_current_stream_capturing():
        _windows_torch(logits, starts, rowEnds[:rows], indices, values, k)
        return

    # Three conditions, each a fact about the kernel: it reads from column 0
    # whatever `rowStarts` says, it is compiled for one k, and it indexes with
    # `stride1` assumed to be 1.
    if contiguous and k == _KERNEL_K and not bool(starts.ne(0).any().item()):
        _prefill(
            logits,
            rowStarts,
            rowEnds,
            indices,
            rows,
            logits.stride(0) if stride0 is None else int(stride0),
            logits.stride(1) if stride1 is None else int(stride1),
            values,
        )
        return

    _windows_torch(logits, starts, rowEnds[:rows], indices, values, k)
