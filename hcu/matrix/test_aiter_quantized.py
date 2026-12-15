# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""HCU integration with the AITER INT8 and sparse attention interfaces."""

from types import SimpleNamespace

import aiter
import pytest
import torch


pytestmark = pytest.mark.skipif(
    "moe_w8a8_decode" not in vars(aiter) or aiter.get_gfx_runtime() != "gfx938",
    reason="requires the matching gfx938 AITER build",
)


def test_v4_quant():
    from atom.model_ops.quant_v4 import act_quant_inplace
    from atom.model_ops.utils import quark_post_load_weights

    torch.manual_seed(611)
    x = torch.randn(17, 256, device="cuda", dtype=torch.bfloat16)
    blocks = x.float().view(17, 2, 128)
    scale = (blocks.abs().amax(-1, keepdim=True) / 448).to(torch.float8_e8m0fnu).float()
    ref = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
    act_quant_inplace(x, scale_fmt="ue8m0")
    assert torch.equal(x, ref.view_as(x).bfloat16())
    # Compare the static packed loader with the same layer given BF16.
    codes = torch.randint(256, (128, 64), device="cuda", dtype=torch.uint8)
    scales = torch.randint(125, 130, (128, 4), device="cuda", dtype=torch.uint8)
    layer = SimpleNamespace(
        qk_nope_head_dim=64,
        v_head_dim=64,
        kv_b_proj=SimpleNamespace(weight_scale=scales),
    )
    from atom.model_ops.quant_v4 import dequant_fp4_e2m1

    source = dequant_fp4_e2m1(codes.view(torch.int8), scales.view(torch.float8_e8m0fnu))
    # The V4 lookup table maps both zero codes to positive zero. Restore
    # sign bits before comparing the bytes from the second quantization.
    nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)
    source.masked_fill_(nibbles == 8, -0.0)
    packed = quark_post_load_weights(layer, codes, "mxfp4")
    unpacked = quark_post_load_weights(layer, source, "mxfp4")
    for a, b in zip(packed, unpacked):
        assert torch.equal(a, b)


def test_v41_candidate_blocks():
    from atom.model_ops.deepseek_v41 import indexer

    torch.manual_seed(12)
    device = "cuda"
    x = torch.randint(-2, 3, (4, 128), device=device).float()
    x[0].zero_()
    visible = torch.tensor([125, 63, 8, 0], device=device, dtype=torch.int32)
    offsets = visible.new_tensor([0, 125, 188, 196])
    starts = visible.new_tensor([0, 16, 24, 25])
    flat = torch.cat([r[:n] for r, n in zip(x, visible.tolist())])
    dense = visible.new_empty(4, 5)
    packed = torch.empty_like(dense)
    maxima = x.new_empty(25)
    indexer.pick_candidate_blocks(x, visible, 8, dense)
    indexer.pick_candidate_blocks_packed(
        flat, offsets, maxima, starts, visible, 8, packed, 128
    )
    assert torch.equal(packed, dense)
    for row, n in enumerate(visible.tolist()):
        scores = [max(x[row, j : min(n, j + 8)].tolist()) for j in range(0, n, 8)]
        if n:
            scores[-1] = float("inf")
        want = sorted(sorted(range(len(scores)), key=lambda j: -scores[j])[:5])
        assert dense[row].tolist() == want + [-1] * (5 - len(want))


@pytest.mark.parametrize("m", [1, 4])
def test_w8_decode(m):
    from adapter.atom_adapter.qwen4_moe import decode_experts
    from adapter.atom_adapter.w8a8 import _decode_aiter

    torch.manual_seed(333)
    experts = SimpleNamespace()
    for name, n, k in [("w13", 1024, 2048), ("w2", 2048, 512)]:
        setattr(
            experts,
            name + "_weight",
            torch.randint(-127, 128, (10, n, k), device="cuda", dtype=torch.int8),
        )
        setattr(
            experts, name + "_weight_scale", torch.rand(10, n, 1, device="cuda") * 0.001
        )
    x = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)
    scores = torch.rand(m, 10, device="cuda")
    weights, ids = scores.topk(9)
    args = x, experts, weights, ids.int()
    # Exercise FP32 accumulation near BF16 rounding boundaries.
    for _ in range(12):
        assert torch.equal(_decode_aiter(*args), decode_experts(*args))
        x.normal_()
        weights.uniform_()


@pytest.mark.parametrize("fp8", [False, True])
def test_plain_mla_write(fp8):
    from atom.model_ops.attention_mla import MLAAttention

    torch.manual_seed(3)
    src = torch.randn(7, 640, device="cuda", dtype=torch.bfloat16)
    src[0, 0] = 400
    key, rope = src[:, :512], src[:, 512:576]
    scale = src.new_tensor(0.25, dtype=torch.float32)
    layer = SimpleNamespace(
        kv_shuffled=False,
        use_seg_mla=False,
        kv_cache_dtype="fp8" if fp8 else "auto",
        _k_scale=scale,
    )
    cache = torch.zeros(
        4, 16, 580, device=src.device, dtype=torch.float8_e4m3fn if fp8 else src.dtype
    )
    slots = torch.tensor([47, 48, 31, 32, -1, 0, 4], device=src.device)

    def write():
        MLAAttention._write_kv(layer, cache[:, :, :576], key, rope[:, None, :], slots)

    write()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        write()
    for _ in range(2):
        cache.zero_()
        slots.copy_(slots.roll(1))
        graph.replay()
        expect = torch.zeros_like(cache, dtype=torch.float32).view(-1, 580)
        rows = src[:, :576].float()
        if fp8:
            rows = (rows / scale).clamp(-448, 448).to(cache.dtype).float()
        expect[slots[slots >= 0], :576] = rows[slots >= 0]
        assert torch.equal(cache.float().view_as(expect), expect)


def test_rms_default():
    from atom.model_ops.layernorm import rmsnorm2d_fwd_, rmsnorm2d_fwd_with_add_

    torch.manual_seed(12)
    x, r = torch.randn(2, 13, 2048, dtype=torch.bfloat16, device="cuda")
    w = torch.randn_like(x[0])
    out = rmsnorm2d_fwd_(x, w, 1.0e-5, 2048)
    y, res = rmsnorm2d_fwd_with_add_(x, w, r, 1.0e-5, 2048)
    assert torch.equal(res, x + r)
    for z, result in [(x, out), (x.float() + r.float(), y)]:
        ref = torch.nn.functional.rms_norm(z.float(), (2048,), w.float(), 1.0e-5)
        assert (result.float() - ref).norm() / ref.norm() < 0.01
