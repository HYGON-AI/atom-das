# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4 plugin regressions. Run the GDN test in the SGLang HCU image."""

from types import SimpleNamespace

import pytest
import torch

from adapter.atom_adapter import sglang_qwen4 as plugin


def test_weight_mapping_is_copied_before_load():
    class Wrapper:
        def load_weights(self, weights):
            assert self.weights_mapping == {"stacked": "expert"}
            return weights

    plugin._patch_weights(SimpleNamespace(Qwen4ExpForConditionalGeneration=Wrapper))
    model = Wrapper()
    mapping = {"stacked": "expert"}
    model._atom_lm = SimpleNamespace(weights_mapping=mapping)
    assert model.load_weights({"loaded"}) == {"loaded"}
    assert model.weights_mapping is not mapping


def test_tuning_guard_preserves_existing_api(monkeypatch):
    import aiter

    marker = object()
    patch = SimpleNamespace(_install_gfx950_bf16_hipblaslt_bypass=lambda: marker)
    tuning = SimpleNamespace(get_GEMM_A16W16_config=object())
    monkeypatch.setattr(aiter, "tuned_gemm", tuning, raising=False)
    plugin._guard_tuning(patch)
    assert patch._install_gfx950_bf16_hipblaslt_bypass() is marker
    del tuning.get_GEMM_A16W16_config
    plugin._guard_tuning(patch)
    assert patch._install_gfx950_bf16_hipblaslt_bypass() is None


def test_commit_survives_both_registration_orders(monkeypatch):
    pytest.importorskip("sglang")
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend as backend,
    )

    from atom.plugin.sglang.attention_backend import gdn_replayssm as replay

    calls = []

    def platform(*args, **kwargs):
        calls.append("platform")

    monkeypatch.setattr(backend, "update_mamba_state_after_mtp_verify", platform)
    monkeypatch.setattr(backend, "_atom_replayssm_commit", False, raising=False)
    monkeypatch.setattr(replay, "_commit_accepted", lambda *args: calls.append("ring"))
    runtime = SimpleNamespace(engaged=True, write_pos=object())
    monkeypatch.setattr(replay, "_RUNTIME", runtime)
    replay.install_sglang_replayssm_commit()
    for overwritten in (False, True):
        if overwritten:
            backend.update_mamba_state_after_mtp_verify = platform
        assert backend._atom_replayssm_commit
        plugin._ensure_commit(backend, replay)
        current = backend.update_mamba_state_after_mtp_verify
        plugin._ensure_commit(backend, replay)
        assert backend.update_mamba_state_after_mtp_verify is current
        runtime.engaged = True
        current(None, None, None, None, None)
        runtime.engaged = False
        current(None, None, None, None, None)
    assert calls == ["ring", "platform"] * 2


def test_native_window_is_forwarded_unchanged():
    view = torch.empty(2, 4, 6).unfold(2, 3, 1).transpose(1, 2)
    cache = SimpleNamespace(intermediate_conv_window=[view])
    verify = plugin._dense_verify(lambda self, **kwargs: kwargs["layer_cache"])
    assert verify(None, layer_cache=cache, bs=1, draft_token_num=4) is cache


def test_incompatible_window_rejected_before_kernel():
    cache = SimpleNamespace(intermediate_conv_window=[torch.empty(2, 4, 32, 3)])
    verify = plugin._dense_verify(lambda *a, **kw: pytest.fail("unexpected kernel call"))
    with pytest.raises(ValueError, match="Incompatible GDN"):
        verify(
            None,
            layer_cache=cache,
            bs=1,
            draft_token_num=4,
            mixed_blocks=torch.empty(1, 4, 64),
            conv_weights=torch.empty(64, 4),
        )


def test_source_plugin_metadata():
    import importlib.metadata

    entries = importlib.metadata.entry_points(group="sglang.srt.plugins")
    if not any(ep.name == "hcu" for ep in entries):
        pytest.skip("requires the HCU SGLang plugin")
    from sglang.srt.models.registry import ModelRegistry

    assert any(
        ep.name == "atom_sglang"
        and ep.value == "atom.plugin.sglang.register:register_plugin"
        for ep in entries
    )
    model = ModelRegistry.models["Qwen4ExpForConditionalGeneration"]
    assert model.__module__ == "atom.plugin.sglang.models.qwen4_exp"


@pytest.mark.parametrize("batch", [1, 2])
@torch.inference_mode()
def test_dense_gdn_verify(batch):
    pytest.importorskip("sglang")
    from atom.plugin.sglang.attention_backend.attention_gdn import SGLangGatedDeltaNet

    torch.manual_seed(476)
    layer = SGLangGatedDeltaNet.__new__(SGLangGatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer.num_k_heads, layer.num_v_heads, layer.tp_size = 16, 32, 1
    layer.head_k_dim = layer.head_v_dim = 128
    layer.activation = "silu"
    layer.conv1d = SimpleNamespace(bias=None)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    layer.A_log, layer.dt_bias = rand(32).float(), rand(32)
    verify = plugin._dense_verify(SGLangGatedDeltaNet._spec_conv_qkv)
    for i in range(8):
        weights = rand(8192, 4)
        slots = torch.arange(batch, device="cuda", dtype=torch.int32)
        indices = (slots + i) % (batch + 1)
        state = rand(batch + 1, 8192, 3)
        src = rand(batch, 4, 8192)
        windows = rand(batch + 1, 4, 8192, 3)
        inactive, original = windows[-1].clone(), state.clone()
        history = torch.cat((state[indices].transpose(1, 2), src), dim=1)
        expected = torch.nn.functional.silu(
            (history.unfold(1, 4, 1).float() * weights.float()).sum(-1)
        )
        q, k, v, _, _ = verify(
            layer,
            layer_cache=SimpleNamespace(intermediate_conv_window=[windows]),
            conv_states=state,
            cache_indices=indices,
            mixed_blocks=src,
            a_blocks=rand(batch, 4, 32),
            b_blocks=rand(batch, 4, 32),
            conv_weights=weights,
            bs=batch,
            draft_token_num=4,
        )
        actual = torch.cat([t.reshape(batch, 4, -1) for t in (q, k, v)], -1)
        assert (expected - actual.float()).norm() / expected.norm() < 0.004
        assert torch.equal(windows[:batch], history[:, 1:].unfold(1, 3, 1))
        assert torch.equal(windows[-1], inactive)
        assert torch.equal(state, original)
