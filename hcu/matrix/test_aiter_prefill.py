# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import aiter
import pytest
import torch
from adapter.aiter_adapter import qwen4_prefill as ops

from adapter.atom_adapter.qwen4_prefill import _chunk, install_qsa


pytestmark = pytest.mark.skipif(
    aiter.get_gfx_runtime() != "gfx938",
    reason="requires gfx938 prefill kernels",
)


@pytest.mark.parametrize("m", [64, 125, 512])
@pytest.mark.parametrize("reset", [True, False])
def test_gdn_chunk(m, reset):
    from atom.model_ops.fla_ops.chunk import chunk_gated_delta_rule
    from atom.model_ops.attention_gdn import fused_gdn_gating

    torch.manual_seed(3451)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    q, k, v = [rand(1, m, h, 128) for h in (16, 16, 32)]
    a, b = rand(2, m, 32)
    g, beta = fused_gdn_gating(rand(32), a, b, rand(32))
    state = torch.randn(3, 32, 128, 128, device="cuda")
    src, dst, mask = [torch.tensor([x], device="cuda") for x in (1, 2, reset)]
    lens = torch.tensor([0, m], device="cuda", dtype=torch.int32)
    initial = state.index_select(0, src)
    initial.masked_fill_(mask.view(-1, 1, 1, 1), 0)
    ref, final = chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        initial_state=initial,
        output_final_state=True,
        cu_seqlens=lens,
        use_qk_l2norm_in_kernel=True,
        o=torch.empty_like(v),
    )
    expected = state.clone().index_copy_(0, dst, final)
    out = _chunk(
        ops,
        q,
        k,
        v,
        g,
        beta,
        state,
        src,
        dst,
        mask,
        torch.empty_like(v),
    )
    assert torch.equal(out, ref)
    assert torch.equal(state, expected)


def test_attention_dispatch():
    from atom.model_ops.qwen4_exp.qsa_attention import Qwen4ExpAttention

    torch.manual_seed(119)
    q = torch.randn(64, 16, 256, device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn(2, 3, 64, 2, 256, device="cuda").to(torch.float8_e4m3fn).unbind()
    ks, vs = torch.rand(2, 3, 64, 2, device="cuda").unbind()
    ids = torch.randint(0, 192, (64, 101), device="cuda", dtype=torch.int32)
    ids[:, 32:64] = -1
    args = (q, ids, ids.new_tensor([[0, 2, 1]]), ids.new_zeros(64), None)
    layer = SimpleNamespace(
        k_cache=k, v_cache=v, k_scale_cache=ks, v_scale_cache=vs, scaling=0.0625
    )
    ref = Qwen4ExpAttention._attend(layer, *args)
    marker = object()
    layer._attend = lambda *args: marker
    install_qsa(layer, ops)
    assert torch.equal(layer._attend(*args), ref)
    assert layer._attend(*args[:4], 1) is marker
    layer.k_scale_cache = None
    assert layer._attend(*args) is marker


def test_gdn_declines_before_writing_state(monkeypatch):
    from atom.model_ops import attention_gdn as gdn
    from adapter.atom_adapter.qwen4_prefill import install_gdn

    # Isolate the per-layer decision without initializing distributed weights.
    impl = object.__new__(gdn.GatedDeltaNet)
    marker = object()
    object.__setattr__(impl, "forward", lambda *args: marker)
    install_gdn(impl, ops)
    metadata = SimpleNamespace(
        num_prefills=1,
        num_decodes=0,
        spec_sequence_masks=None,
        ssm_checkpoints=None,
        keep_intermediate_states=False,
        num_actual_tokens=64,
        non_spec_query_start_loc=torch.tensor([0, 64]),
    )
    # No cache is bound. Reading it before falling back would fail this test.
    ctx = SimpleNamespace(attn_metadata=SimpleNamespace(gdn_metadata=metadata))
    monkeypatch.setattr(gdn, "get_forward_context", lambda: ctx)
    x = torch.empty(64, 8192, dtype=torch.bfloat16)
    out = torch.empty(64, 32, 128, dtype=x.dtype)
    for key, value in (
        ("num_prefills", 2),
        ("num_decodes", 1),
        ("spec_sequence_masks", torch.tensor([True])),
        ("ssm_checkpoints", {}),
        ("keep_intermediate_states", True),
        ("num_actual_tokens", 63),
        ("non_spec_query_start_loc", None),
    ):
        with monkeypatch.context() as change:
            change.setattr(metadata, key, value)
            assert impl.forward(x, None, None, out, "") is marker


@torch.inference_mode()
def test_qwen4_moe_tiles_preserve_routes():
    if ops._boltops() is None:
        pytest.skip("requires the BoltOps per-channel W8A8 kernels")

    torch.manual_seed(938)
    with torch.device("cuda"):
        w13 = torch.randint(-127, 128, (257, 1024, 2048), dtype=torch.int8)
        w2 = torch.randint(-127, 128, (257, 2048, 512), dtype=torch.int8)
        s13 = torch.rand(257, 1024, 1) * 0.0004
        s2 = torch.rand(257, 2048, 1) * 0.0004
        x = torch.randn(4096, 2048, dtype=torch.bfloat16)
        ids = torch.rand(4096, 256).topk(9).indices.int()
        ids[:, -1] = 256
        weights = torch.rand(4096, 9)
        weights[:, :8] /= weights[:, :8].sum(1, keepdim=True)

    def run(rows):
        return ops.moe_w8a8_prefill(
            x[rows], w13, s13, w2, s2, ids[rows], weights[rows]
        )

    # Compare to the original 16x128x128 tile, including the last
    # partial block, the shared expert and out-of-order token IDs.
    for m in (8, 12, 16, 513, 1024, 1025, 2048, 2049, 3072, 4096):
        selected = torch.linspace(m - 1, 0, 7, device="cuda").long()
        actual = run(slice(m))
        expected = run(selected)
        assert torch.equal(actual[selected], expected)
