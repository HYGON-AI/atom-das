# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Stable row-local selection with device-resident bounds."""

import torch
import triton
import triton.language as tl


@triton.jit
def _window_sort(
    x, starts, ends, ids, values, sx, dx, si, di, sv, dv, width, k, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    lo = tl.load(starts + row)
    hi = tl.load(ends + row)
    valid = (col >= lo) & (col < hi) & (col < width)
    score = tl.load(x + row * sx + col * dx, valid, 0.0).to(tl.float32)
    # Order float bits as signed integers. Keep both signed zeros equal.
    # Break ties before truncation, even at the kth position. A valid
    # negative infinity must still rank ahead of a masked column.
    bits = score.to(tl.int32, bitcast=True)
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    rank = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    key = rank.to(tl.int64) * BLOCK + (BLOCK - 1 - col)
    ordered = tl.sort(tl.where(valid, key, -1 << 60), descending=True)
    idx = tl.where(ordered == (-1 << 60), -1, BLOCK - 1 - (ordered & (BLOCK - 1))).to(
        tl.int32
    )
    tl.store(ids + row * si + col * di, idx, col < k)
    if values is not None:
        y = tl.load(x + row * sx + idx * dx, (idx >= 0) & (col < k), 0.0)
        tl.store(values + row * sv + col * dv, y, col < k)


@triton.jit
def _window_merge(
    x, starts, ends, ids, values, sx, dx, si, di, sv, dv, width, k, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    lo = tl.maximum(0, tl.load(starts + row))
    hi = tl.minimum(width, tl.load(ends + row))
    col = tl.arange(0, BLOCK)
    ordered = tl.full((BLOCK,), -1 << 62, tl.int64)
    for offset in range(lo, hi, BLOCK):
        pos = offset + col
        score = tl.load(x + row * sx + pos * dx, pos < hi, 0.0).to(tl.float32)
        # Signed float order with both zeros equal. Lower ids win ties before
        # truncation. Masked lanes sort below even a valid negative infinity.
        bits = score.to(tl.int32, bitcast=True)
        bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
        rank = bits ^ ((bits >> 31) & 0x7FFFFFFF)
        key = rank.to(tl.int64) * 2147483648 + (2147483647 - pos)
        keys = tl.where(pos < hi, key, -1 << 62)
        merged = tl.reshape(tl.join(ordered, keys), (2 * BLOCK,))
        ordered = tl.topk(merged, BLOCK)
    idx = tl.where(ordered == (-1 << 62), -1, 2147483647 - (ordered & 2147483647)).to(
        tl.int32
    )
    tl.store(ids + row * si + col * di, idx, col < k)
    if values is not None:
        y = tl.load(x + row * sx + idx * dx, (idx >= 0) & (col < k), 0.0)
        tl.store(values + row * sv + col * dv, y, col < k)


def window_topk(x, starts, ends, ids, values, rows, k):
    """Return absolute columns, ordered by decreasing score and increasing id."""
    width = x.size(1)
    if not rows or not k:
        return
    n = min(width, k)
    if n < k:
        ids[:rows, n:k].fill_(-1)
        if values is not None:
            values[:rows, n:k].zero_()
    if not n:
        return
    # A single sort wins for short rows. For large prefill batches, keep
    # only a tile of winners in registers, bounding workspace per row.
    merge = width > 4096 and rows >= 128 and 256 <= n <= 2048
    if x.is_cuda and (width <= 4096 or merge):
        kernel = _window_merge if merge else _window_sort
        block = n if merge else width
        with torch.cuda.device(x.device):
            kernel[(rows,)](
                x,
                starts.contiguous(),
                ends.contiguous(),
                ids,
                values,
                *x.stride(),
                *ids.stride(),
                *(values.stride() if values is not None else (0, 0)),
                width,
                n,
                triton.next_power_of_2(max(block, 2)),
            )
        return

    # Bound workspace for wide prefill batches. Shift each window to the
    # left so stable sorting keeps real -inf entries before masked padding.
    chunk = max(1, (1 << 21) // width)
    cols = torch.arange(width, device=x.device)
    for start in range(0, rows, chunk):
        sl = slice(start, min(start + chunk, rows))
        lo = starts[sl, None].long().clamp(0, width)
        hi = ends[sl, None].long().clamp(0, width)
        pos = lo + cols
        shifted = x[sl].gather(1, pos.clamp_max(width - 1))
        shifted.masked_fill_(pos >= hi, -torch.inf)
        order = shifted.argsort(dim=1, descending=True, stable=True)[:, :n]
        chosen = lo + order
        ids[sl, :n] = torch.where(chosen < hi, chosen, -1)
        if values is not None:
            values[sl, :n] = torch.where(chosen < hi, shifted.gather(1, order), 0.0)
