# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""gfx938 Qwen4 verification segments, including address and graph reuse."""

from types import SimpleNamespace

import pytest
import torch
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.quant import per_token_quant_hip


@pytest.fixture(autouse=True)
def _gfx938():
    pytest.importorskip("flydsl")
    if not torch.cuda.is_available() or get_gfx() != "gfx938":
        pytest.skip("gfx938 required")
    torch.manual_seed(183)


@pytest.mark.parametrize("m", [1, 4])
@torch.inference_mode()
def test_router(m):
    from adapter.atom_adapter.qwen4_flydsl import project
    from adapter.atom_adapter.qwen4_router import route

    w = torch.randn(257, 2048, device="cuda", dtype=torch.bfloat16) * 0.01
    for zero in (False, True):
        x = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)
        if zero:
            x[-1].zero_()
        ids = x.new_full((m, 9), -1, dtype=torch.int32)
        weights = x.new_empty((m, 9), dtype=torch.float32)
        logits, xq, scale = project(x, w, quant=True, ids=ids)
        assert (ids[:, 8] == 256).all()
        expected = x.float() @ w.float().T
        torch.testing.assert_close(logits.float(), expected, rtol=0.0041, atol=0.0001)
        q, s = per_token_quant_hip(x, quant_dtype=torch.int8)
        torch.testing.assert_close(xq, q, rtol=0, atol=1)
        torch.testing.assert_close(scale, s)
        ids.fill_(-1)
        cq, cs = route(x, w, ids, weights)
        torch.testing.assert_close(cq, xq)
        torch.testing.assert_close(cs, scale)
        top = logits[:, :256].argsort(dim=1, descending=True, stable=True)[:, :8]
        assert torch.equal(ids[:, :8], top) and (ids[:, 8] == 256).all()
        selected = logits.float().gather(1, top)
        torch.testing.assert_close(weights[:, :8], selected.softmax(1))
        torch.testing.assert_close(weights[:, 8], logits[:, 256].float().sigmoid())


@torch.inference_mode()
def test_selector_replay_ties_padding_and_tail():
    from adapter.atom_adapter.qwen4_flydsl import select_expand

    scores = torch.zeros(4, 2048, device="cuda")
    ctx = scores.new_full((1,), 8192, dtype=torch.int32)
    req = scores.new_zeros((4,), dtype=torch.int32)
    pos = scores.new_zeros((4,), dtype=torch.int64)
    select_expand(scores, pos, req, ctx)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = select_expand(scores, pos, req, ctx)
    for lengths in ([1, 2047, 4099, 8192], [17, 0, 4095, 2048]):
        pos.copy_(torch.tensor(lengths, device="cuda") - 1)
        graph.replay()
        for row, length in enumerate(lengths):
            groups, tail = divmod(length, 4)
            expected = out.new_full((2051,), -1)
            end = min(512, groups) * 4
            expected[:end] = torch.arange(end, device="cuda")
            expected[end : end + tail] = 4 * groups + torch.arange(tail, device="cuda")
            torch.testing.assert_close(out[row], expected)
    scores[:, 600] = 1
    req[:2] = -1
    graph.replay()
    assert (out[:2] == -1).all()
    assert out[2, 0] == 2400 and out[2, 4] == 0 and out[2, 2048] == 4092


@torch.inference_mode()
def test_paged_index_update():
    from adapter.atom_adapter.qwen4_index import update

    freq = torch.randn(128, 32, device="cuda")
    rope = SimpleNamespace(cos_cache=freq.cos(), sin_cache=freq.sin())
    w = freq.new_empty(128, dtype=torch.bfloat16).normal_()
    packed = w.new_empty(4, 640).normal_()
    raw = w.new_empty(2, 16, 1, 128).normal_()
    compressed = w.new_zeros(2, 4, 1, 128)
    axes = torch.randint(0, 128, (2, 16, 1, 3), device="cuda")
    positions = torch.randint(0, 128, (3, 4), device="cuda")
    slots = axes.new_tensor([18, 19, -1, 21])
    groups = axes.new_tensor([-1, 4, -1, -1])
    original = raw.clone()
    queries = update(packed, w, rope, positions, slots, raw, axes)
    update(raw, w, rope, None, groups, compressed, axes)

    def reference(src, pos):
        x = src.float()
        norm = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1.0e-6)
        x = (x * norm * (1.0 + w.float())).bfloat16()
        f = torch.arange(32, device="cuda")
        c = rope.cos_cache[pos[f % 3].T, f][:, None, :].bfloat16()
        s = rope.sin_cache[pos[f % 3].T, f][:, None, :].bfloat16()
        a, b = x[:, :, :32], x[:, :, 32:64]
        return torch.cat([a * c - b * s, b * c + a * s, x[:, :, 64:]], -1)

    assert torch.equal(raw[1, 2:4, 0], packed[:2, 512:])
    assert torch.equal(axes[1, 2:4, 0], positions[:, :2].T)
    assert torch.equal(raw[1, 4], original[1, 4])
    assert not compressed[0].any() and not compressed[1, 1:].any()
    pooled = raw[1, :4].float().mean(0, keepdim=True).bfloat16()
    for result, expected in (
        (queries, reference(packed[:, :512].reshape(4, 4, 128), positions)),
        (compressed[1, :1], reference(pooled, axes[1, 0].T)),
    ):
        torch.testing.assert_close(
            result.float(), expected.float(), rtol=0.01, atol=0.001
        )
