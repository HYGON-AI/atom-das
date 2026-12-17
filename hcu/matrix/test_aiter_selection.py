# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Selection, routing and padding on HCU, including replayed metadata."""

import pytest
import torch

import aiter
from aiter.ops.shuffle import interleave_gate_up_rows
from compat.aiter.atom_compat.topk import topk_per_row_prefill


@pytest.mark.parametrize(
    "rows,width,k",
    [
        (1, 513, 512),
        (4, 4096, 2048),
        (1024, 1024, 512),
        (4, 8193, 512),
        (128, 8193, 512),
        (4, 3, 8),
    ],
)
def test_window(rows, width, k):
    torch.manual_seed(56)
    dev = "cuda"
    x = torch.randint(-3, 4, (rows, width * 2), device=dev).float()[:, ::2]
    x[0].zero_()
    if rows > 1:
        x[1].fill_(-torch.inf)
    start = torch.zeros(rows, device=dev, dtype=torch.int32)
    end = torch.full_like(start, width)
    idx = torch.empty(rows, 2 * k, dtype=torch.int32, device=dev)[:, ::2]
    val = torch.empty_like(idx, dtype=torch.float32)

    def run():
        aiter.top_k_per_row_prefill(x, start, end, idx, val, rows, *x.stride(), k)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    cpu = x.cpu()
    for offset in (0, 64, 256):
        start[:] = offset
        if offset:
            end[::3] = offset
            end[1::3] = offset + 3
        graph.replay()
        want = torch.full((rows, k), -1, dtype=torch.int32)
        scores = torch.zeros_like(want, dtype=torch.float32)
        for r, (a, b) in enumerate(zip(start.tolist(), end.tolist())):
            order = cpu[r, a:b].argsort(descending=True, stable=True)[:k] + a
            want[r, : len(order)] = order
            scores[r, : len(order)] = cpu[r, order]
        assert torch.equal(idx.cpu(), want)
        assert torch.equal(val.cpu(), scores)
    if k == 2048:
        old, _ = topk_per_row_prefill(x.contiguous(), start, end)
        assert torch.equal(old, idx)


def test_sampling():
    x = torch.tensor([[1, 3, 3, 3], [5, 4, 5, 3]], device="cuda", dtype=torch.bfloat16)
    y = torch.empty((2, 1), device=x.device, dtype=torch.int32)
    _, ids = aiter.topk_select(x, 1, tie="low", output_idx=y)
    assert ids is y and ids.tolist() == [[1], [0]]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        aiter.topk_select(x, 1, tie="low", output_idx=y)
    x.copy_(x.flip(0))
    g.replay()
    assert y.tolist() == [[0], [1]]
    for dim in (0, -1):
        for tie in ("high", "low"):
            vals, ids = aiter.topk_select(
                x, 2, dim, tie=tie, sorted=True, return_value=True
            )
            src = x if tie == "low" else x.flip((dim,))
            ref = src.argsort(dim=dim, stable=True, descending=True).narrow(dim, 0, 2)
            if tie == "high":
                ref = x.size(dim) - 1 - ref
            assert torch.equal(ids.long(), ref)
            assert torch.equal(vals, x.gather(dim, ref))


@pytest.mark.parametrize("mode", ["softmax", "sigmoid", "sqrtsoftplus"])
@pytest.mark.parametrize("renorm", [True, False])
def test_route(mode, renorm):
    torch.manual_seed(6)
    rows, experts, k = 13, 128, 8
    shared = 3 if mode == "softmax" else 0
    x = torch.randn(rows, experts + shared, device="cuda")
    w = x.new_full((rows, k + shared + 1), -7.0)
    ids = torch.full((rows, k + 1), -7, device=x.device, dtype=torch.int32)
    mapping = torch.empty_like(ids[:, :k]).contiguous()
    valid = ids.new_tensor(rows)
    bias = torch.randn(experts, device=x.device)

    def route():
        if shared:
            aiter.topk_softmax(
                w, ids[:, :k], mapping, x, renorm, shared, "sigmoid", valid
            )
        else:
            aiter.topk_gating(
                w[:, :k],
                ids[:, :k],
                x,
                bias,
                renorm,
                1.5,
                score_func=mode,
                num_valid_rows=valid,
            )

    route()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        route()
    for n in (0, 7, rows):
        valid.fill_(n)
        g.replay()
        if shared:
            scores = x[:, :experts].softmax(-1)
            rank = x[:, :experts]
            torch.testing.assert_close(w[:, k:-1], x[:, experts:].sigmoid())
            ref = torch.arange(k * rows, device=x.device).reshape(k, rows).T.int()
            ref[n:] = -1
            assert torch.equal(mapping, ref)
        else:
            scores = (
                x.sigmoid()
                if mode == "sigmoid"
                else torch.nn.functional.softplus(x).sqrt()
            )
            rank = scores + bias
        want = rank.argsort(dim=1, stable=True, descending=True)[:, :k]
        weights = scores.gather(1, want)
        if renorm:
            weights /= weights.sum(1, keepdim=True)
        if not shared:
            weights *= 1.5
        weights[n:] = 0
        want[n:] = -1
        assert torch.equal(ids[:, :k].long(), want)
        assert (ids[:, -1] == -7).all() and (w[:, -1] == -7).all()
        torch.testing.assert_close(w[:, :k], weights, rtol=1e-5, atol=1e-6)


def test_interleave():
    x = torch.randn(6, 7, 8, device="cuda")[:, :, ::2]
    y = interleave_gate_up_rows(x)
    assert torch.equal(torch.cat([y[::2], y[1::2]]), x)
    with pytest.raises(ValueError):
        interleave_gate_up_rows(x[:3])
    with pytest.raises(ValueError):
        interleave_gate_up_rows(x.new_empty(()))


def test_legacy_softmax():
    torch.manual_seed(7)
    logits = torch.randn(12, 128, device="cuda")
    weights = logits.new_empty(12, 8)
    ids = torch.empty_like(weights, dtype=torch.int32)
    mapping = torch.empty_like(ids)
    aiter.topk_softmax(weights, ids, mapping, logits, True)
    scores, want = logits.topk(8, dim=1)
    assert torch.equal(want, ids.long())
    torch.testing.assert_close(weights, scores.softmax(1))
