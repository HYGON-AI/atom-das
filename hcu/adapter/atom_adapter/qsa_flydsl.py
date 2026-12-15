# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""FlyDSL reduction for ATOM's per-token sparse paged GQA partials."""

import functools
import logging
import os

import flydsl.compiler as fc
import flydsl.expr as fx
import torch


@functools.cache
def _log_shape(tokens, heads, splits, tile):
    logging.getLogger("atom").info(
        "FlyDSL QSA reduce: tokens=%d heads=%d splits=%d tile=%d",
        tokens,
        heads,
        splits,
        tile,
    )


@fc.kernel
def _reduce(
    out: fx.Pointer,
    acc: fx.Pointer,
    maxima: fx.Pointer,
    sums: fx.Pointer,
    widths: fx.Pointer,
    heads: fx.Constexpr,
    splits: fx.Constexpr,
    tile: fx.Constexpr,
):
    row = fx.block_idx.x
    col = fx.thread_idx.x
    start = row * splits
    width = widths[row // heads]
    # The producer rounds each segment up to a whole KV tile and exits
    # without writing trailing segments. Only the first count are valid.
    chunk = ((width + splits * tile - 1) // (splits * tile)) * tile
    count = (width + chunk - 1) // fx.max(chunk, fx.Int32(1))
    peak = fx.Float32(-1.0e20)
    for i in fx.range(count):
        peak = fx.max(peak, maxima[start + i])
    numerator = fx.Float32(0.0)
    denom = fx.Float32(0.0)
    for i in fx.range(count):
        k = start + i
        coeff = (maxima[k] - peak).exp2()
        numerator = numerator + acc[k * 256 + col] * coeff
        denom = denom + sums[k] * coeff
    out[row * 256 + col] = fx.BFloat16(numerator / fx.max(denom, fx.Float32(1.0e-20)))


@fc.jit
def _launch(
    out: fx.Pointer,
    acc: fx.Pointer,
    maxima: fx.Pointer,
    sums: fx.Pointer,
    widths: fx.Pointer,
    rows: fx.Constexpr,
    heads: fx.Constexpr,
    splits: fx.Constexpr,
    tile: fx.Constexpr,
    stream: fx.Stream = fx.Stream(None),  # noqa: B008 - FlyDSL stream placeholder
):
    _reduce(out, acc, maxima, sums, widths, heads, splits, tile).launch(
        grid=(rows, 1, 1), block=(256, 1, 1), stream=stream
    )


def reduce_split_k(out, target, partial_max, partial_sum, widths, kv_splits, tile_size):
    if kv_splits == 1:
        return
    if out.shape[2] != 256 or out.dtype != torch.bfloat16 or not out.is_contiguous():
        raise ValueError("FlyDSL QSA reduce expects contiguous BF16 D=256")
    _log_shape(out.size(0), out.size(1), kv_splits, tile_size)
    if os.getenv("ATOM_HCU_QWEN4_SEGMENTS") == "1":
        from .qwen4_flydsl import launch

        launch(
            _launch,
            (out, target, partial_max, partial_sum, widths),
            (out.size(0) * out.size(1), out.size(1), kv_splits, tile_size),
        )
        return
    ptrs = [
        fc.from_c_void_p(dtype, tensor.data_ptr())
        for tensor, dtype in zip(
            (out, target, partial_max, partial_sum, widths),
            (fx.BFloat16, fx.Float32, fx.Float32, fx.Float32, fx.Int32),
        )
    ]
    _launch(
        *ptrs,
        out.size(0) * out.size(1),
        out.size(1),
        kv_splits,
        tile_size,
        stream=torch.cuda.current_stream(),
    )
