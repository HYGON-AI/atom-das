# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the TP1 compressed Qwen4 checkpoint."""

import torch
from adapter.atom_adapter.w8a8 import Linear, Table, _expert_load


def test_gate_and_q_scales_follow_weights():
    layer = Linear(2, 9216, {"q": (0, 8192), "k": (8192, 512), "v": (8704, 512)})
    for p in (layer.weight, layer.weight_scale):
        for tag, rows in (("v", 512), ("k", 512), ("q", 8192)):
            if tag == "q":
                src = torch.arange(32).repeat_interleave(256)
            else:
                src = torch.full((rows,), 40 if tag == "k" else 41)
            p.weight_loader(p, src[:, None].expand(-1, p.size(1)).to(p.dtype), tag)
        expected = list(range(1, 32, 2)) + list(range(0, 32, 2)) + [40, 40, 41, 41]
        assert p[::256, 0].tolist() == expected


def test_routed_and_shared_do_not_overwrite_each_other():
    for dtype in (torch.int8, torch.float32):
        p = torch.empty(257, 4, 1, dtype=dtype)
        p._missing_parts = {None, "up", "gate", "down"}
        _expert_load(p, torch.full_like(p[0, :2], 6), "up")
        _expert_load(p, torch.full_like(p[0, :2], 5), "gate")
        _expert_load(p, torch.ones_like(p[:256]))
        assert p[-1, :, 0].tolist() == [5, 5, 6, 6]
        assert torch.all(p[:256] == 1)
        _expert_load(p, torch.full_like(p[0], 9), "down")
        assert torch.all(p[256] == 9)


def test_table_uses_per_row_scales():
    with torch.device("cuda"):
        table = Table(256, 4, "ple")
    table.load_scale(table.weight_scale, torch.tensor([[0.25], [2.0]]), 127)
    table.load_shard(127, 254, torch.full((2, 4), -4, dtype=torch.int8))
    try:
        table.process_weights_after_loading()
    except ValueError as e:
        assert "Missing" in str(e)
    else:
        raise AssertionError("incomplete table accepted")
    for i in range(127):
        table.load_scale(table.weight_scale, torch.ones(2, 1), i)
        table.load_shard(i, i * 2, torch.zeros((2, 4), dtype=torch.int8))
    table.process_weights_after_loading()
    ids = torch.tensor([255, 254, 255], device="cuda")
    out = table(ids)
    assert out.dtype == torch.bfloat16
    assert out[:, 0].tolist() == [-8, -1, -8]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = table(ids)
    ids.copy_(torch.tensor([254, 255, -1], device="cuda"))
    graph.replay()
    assert replay[:, 0].tolist() == [-1, -8, 0]


@torch.inference_mode()
def test_w8a8_dense():
    layer = Linear(2048, 2048).cuda()
    layer.weight.random_(-127, 128)
    layer.weight_scale.uniform_(0.0001, 0.003)
    x = torch.randn((4, 2048), device="cuda", dtype=torch.bfloat16)
    scale = x.float().abs().amax(-1, keepdim=True) / 127
    xq = (x.float() / scale).round().clamp(-127, 127)
    expected = (xq @ layer.weight.float().T) * scale * layer.weight_scale.T
    assert (layer(x).float() - expected).norm() / expected.norm() < 0.005


@torch.inference_mode()
def test_qsa_merge_replay_with_new_widths():
    import pytest

    pytest.importorskip("flydsl")
    from adapter.atom_adapter.qsa_flydsl import reduce_split_k

    # Unwritten tiles are not zeroed by the producer. A stale width would
    # consume the poison values when the same graph replays on shorter rows.
    shape = (4, 16, 16)
    acc = torch.randn((*shape, 256), device="cuda", dtype=torch.float32)
    maxima = torch.randn(shape, device="cuda", dtype=torch.float32)
    sums = torch.rand_like(maxima) + 1
    widths = torch.full((4,), 1024, device="cuda", dtype=torch.int32)
    out = torch.empty((4, 16, 256), device="cuda", dtype=torch.bfloat16)

    def merge():
        reduce_split_k(out, acc, maxima, sums, widths, 16, 32)

    merge()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        merge()
    widths.copy_(torch.tensor([0, 19, 515, 2051], device="cuda"))
    expected = torch.zeros_like(out)
    for row, count in enumerate((0, 1, 9, 13)):
        for buf in (acc, maxima, sums):
            buf[row, :, count:] = torch.nan
        if count:
            a = maxima[row, :, :count]
            weights = torch.exp2(a - a.amax(-1, keepdim=True))
            numerator = (acc[row, :, :count] * weights[..., None]).sum(1)
            denom = (sums[row, :, :count] * weights).sum(1, keepdim=True)
            expected[row] = numerator / denom
    graph.replay()
    torch.testing.assert_close(out, expected, rtol=0.01, atol=0.0001)


@torch.inference_mode()
def test_decode_experts_with_permuted_routes():
    from types import SimpleNamespace

    from adapter.atom_adapter.qwen4_moe import decode_experts
    from aiter.ops.quant import per_token_quant_hip

    def dequantize(x):
        quant, scale = per_token_quant_hip(x.contiguous(), quant_dtype=torch.int8)
        return quant.float() * scale

    def matrix(n, k):
        return torch.randint(-127, 128, (9, n, k), device="cuda", dtype=torch.int8)

    def scales(n):
        return torch.rand(9, n, 1, device="cuda") * 0.0002 + 0.0001

    e = SimpleNamespace(
        w13_weight=matrix(1024, 2048),
        w13_weight_scale=scales(1024),
        w2_weight=matrix(2048, 512),
        w2_weight_scale=scales(2048),
    )
    for m in (1, 4):
        ids = torch.rand(m, 9, device="cuda").argsort(dim=1).int()
        probs = torch.rand(m, 9, device="cuda")
        x = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)
        actual = decode_experts(x, e, probs, ids)

        w13 = e.w13_weight[ids] * e.w13_weight_scale[ids]
        g, u = (w13 @ dequantize(x)[:, None, :, None]).squeeze(-1).chunk(2, -1)
        mid = dequantize((torch.nn.functional.silu(g) * u).bfloat16())
        w2 = e.w2_weight[ids] * e.w2_weight_scale[ids]
        down = (w2 @ mid.unsqueeze(-1)).squeeze(-1)
        expected = (probs.unsqueeze(-1) * down).sum(1)
        assert (actual.float() - expected).norm() / expected.norm() < 0.02
