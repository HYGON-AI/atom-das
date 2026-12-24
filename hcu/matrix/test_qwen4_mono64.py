# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Mono64 dispatch and packing checks without a checkpoint or a device."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from adapter.atom_adapter.qwen4_mono64 import flydsl_runtime, runtime


@pytest.mark.parametrize("rows,prefills,decodes", [(1, 0, 0), (4, 1, 0), (4, 0, 1)])
def test_preserve_fallback_inputs(monkeypatch, rows, prefills, decodes):
    from adapter.atom_adapter.qwen4_mono64 import dispatch

    md = SimpleNamespace(
        replayssm=True,
        replayssm_cache_len=16,
        replayssm_max_query_len=4,
        num_spec_decodes=1,
        num_actual_tokens=rows,
        num_prefills=prefills,
        num_decodes=decodes,
        replayssm_fork_slots=None,
        spec_state_indices_in_tensor=None,
    )
    ctx = SimpleNamespace(attn_metadata=SimpleNamespace(gdn_metadata=md))
    monkeypatch.setattr(dispatch, "get_forward_context", lambda: ctx)
    original = Mock()
    layer = SimpleNamespace(
        layer_type="linear_attention", fused_hc=True, forward=original
    )
    dispatch.install(layer, "flydsl:unused")
    x = torch.empty(rows, 8192, dtype=torch.bfloat16)
    args = (torch.arange(rows), x, torch.arange(rows), (x, x), None)
    assert layer.forward(*args) is original.return_value
    original.assert_called_once_with(*args)


@pytest.mark.parametrize("mtp", [True, False])
def test_pending_injection_only_for_mtp(mtp):
    from adapter.atom_adapter.qwen4_mono64 import dispatch

    apply = Mock()

    class Target:
        def __init__(self):
            self.return_hc_state = mtp
            self.config = SimpleNamespace(rms_norm_eps=1e-6, linear_conv_kernel_dim=4)
            self.layers = []
            self.hyper_connection_mixer = SimpleNamespace(apply_pending=apply)

    dispatch.install_target(Target, "flydsl:unused")
    mix = Target().hyper_connection_mixer.apply_pending
    x, pending = object(), object()
    if mtp:
        # A fused last layer has already applied both residual injections.
        assert mix(x, None) is x
        apply.assert_not_called()
    else:
        assert mix is apply
    assert mix(x, pending) is apply.return_value
    apply.assert_called_once_with(x, pending)


@pytest.mark.parametrize(
    "arch,cu,wave", [("gfx936", 64, 64), ("gfx938", 63, 64), ("gfx938", 64, 32)]
)
def test_reject_unsupported_grid(monkeypatch, arch, cu, wave):
    props = SimpleNamespace(gcnArchName=arch, multi_processor_count=cu, warp_size=wave)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    with pytest.raises(RuntimeError, match="64-CU gfx938 with wave64"):
        flydsl_runtime.load("unused", False, 0)


def test_shared_expert_and_router_padding():
    # Use broadcast placeholders for the other projections. The last tile
    # must hold row 256 plus 15 padded rows, even for a shared expert.
    zero = torch.zeros((), dtype=torch.bfloat16)
    weights = [zero.expand(*shape) for _, *shape in runtime.WEIGHTS[:10]]
    router = torch.arange(257, dtype=torch.float32).to(torch.bfloat16).view(-1, 1)
    weights[9] = router.expand(-1, 2048)
    packed, _ = flydsl_runtime.pack_weights(weights, [zero.expand(64, 2048)])
    last = packed[9][-1]
    assert torch.all(last[..., 0, :] == 256)
    assert not torch.count_nonzero(last[..., 1:, :])


def test_mono64_backend_precedence(monkeypatch):
    from adapter.atom_adapter.qwen4_w8a8 import _mono64_backend

    flag = "ATOM_HCU_QWEN4_MONO64"
    monkeypatch.delenv(flag, raising=False)
    monkeypatch.delenv(flag + "_LIB", raising=False)
    assert _mono64_backend() is None
    monkeypatch.setenv(flag + "_LIB", "flydsl:prebuilt")
    assert _mono64_backend() == "flydsl:prebuilt"
    monkeypatch.setenv(flag, "0")
    assert _mono64_backend() is None
    monkeypatch.setenv(flag, "1")
    assert _mono64_backend() == "flydsl"
    monkeypatch.delenv(flag + "_LIB")
    assert _mono64_backend() == "flydsl"


def test_preload_target_kinds_before_forward(monkeypatch):
    from unittest.mock import call

    from adapter.atom_adapter.qwen4_mono64 import dispatch

    load = Mock()
    monkeypatch.setattr(flydsl_runtime, "load", load)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)

    class Target:
        def __init__(self, mtp):
            self.return_hc_state = mtp
            self.config = SimpleNamespace(rms_norm_eps=1e-6, linear_conv_kernel_dim=4)
            self.layers = [
                SimpleNamespace(layer_type=kind, fused_hc=True, forward=Mock())
                for kind in ["linear_attention", "linear_attention", "full_attention"]
            ]
            self.hyper_connection_mixer = SimpleNamespace(apply_pending=Mock())

    dispatch.install_target(Target, "flydsl")
    Target(False)
    load.assert_not_called()
    model = Target(True)
    assert load.call_args_list == [call(None, False, 1), call(None, True, 1)]
    for layer in model.layers:
        layer.forward.__wrapped__.assert_not_called()


def test_no_module_load_during_capture(monkeypatch):
    props = SimpleNamespace(
        gcnArchName="gfx938", multi_processor_count=64, warp_size=64
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="before graph capture"):
        flydsl_runtime.load(None, False, 99)


@pytest.mark.parametrize(
    "library,pages,eligible",
    [
        ("flydsl", 0, False),
        ("flydsl", 8448, True),
        ("flydsl", 16384, True),
        ("flydsl", 16385, False),
        ("flydsl:/prebuilt", 512, True),
        ("flydsl:/prebuilt", 513, False),
        ("libmono64.so", 513, False),
    ],
)
def test_qsa_page_limit(library, pages, eligible):
    from adapter.atom_adapter.qwen4_mono64 import dispatch

    layer, ctx = Mock(), Mock()
    a = layer.self_attn
    a.kv_format, a.index_format = "fp8", "bf16"
    a.k_cache.size.return_value = 16
    a.indexer.index_n_heads, a.indexer.index_head_dim = 4, 128
    a.indexer.token_topk, a.indexer.compress_ratio = 2048, 4
    rope = a.rotary_emb
    rope.rotary_dim, rope.mrope_section = 64, [11, 11, 10]
    rope.is_neox_style = rope.mrope_interleaved = True
    md = ctx.attn_metadata.qsa_metadata
    md.block_tables = torch.empty(1, pages, dtype=torch.int32)
    result = dispatch._qsa(layer, ctx, torch.arange(4), library)
    assert (result is not None) == eligible
    assert md.for_tokens.called == eligible


@pytest.mark.parametrize("batch", range(1, 6))
def test_verify_shapes(batch):
    from adapter.atom_adapter.qwen4_mono64.dispatch import target_batch

    md = SimpleNamespace(
        replayssm=True,
        replayssm_cache_len=16,
        replayssm_max_query_len=4,
        num_spec_decodes=batch,
        num_actual_tokens=4 * batch,
        num_prefills=0,
        num_decodes=0,
        replayssm_fork_slots=None,
        spec_state_indices_in_tensor=None,
    )
    assert target_batch(md, 4 * batch, True) == (batch if batch <= 4 else 0)
    assert target_batch(md, 4 * batch, False) == (1 if batch == 1 else 0)
    assert not target_batch(md, 4 * batch - 1, True)
    md.ssm_checkpoints = {"write": True}
    assert not target_batch(md, 4 * batch, True)


@pytest.mark.parametrize("batch", range(1, 6))
def test_draft_shapes(batch):
    from adapter.atom_adapter.qwen4_mono64.dispatch import draft_batch

    md = SimpleNamespace(block_tables=torch.empty(batch, 512))
    ctx = SimpleNamespace(
        attn_metadata=SimpleNamespace(qsa_metadata=md),
        context=SimpleNamespace(is_prefill=False),
    )
    for rows in (batch, 4 * batch):
        assert draft_batch(ctx, rows) == (batch if batch <= 4 else 0)
    assert not draft_batch(ctx, 2 * batch)
    ctx.context.is_prefill = True
    assert not draft_batch(ctx, batch)
    ctx.attn_metadata.qsa_metadata = None
    assert not draft_batch(ctx, 4 * batch)


def test_batch_rejects_prebuilt():
    for backend in ("flydsl:unused", "unused.so"):
        with pytest.raises(ValueError, match="FlyDSL JIT"):
            runtime.Kernel(backend, batched=True)
        with pytest.raises(ValueError, match="FlyDSL JIT"):
            runtime.Kernel(backend, True, draft=True)


def test_preload_batch_and_draft(monkeypatch):
    from unittest.mock import call

    from adapter.atom_adapter.qwen4_mono64 import dispatch

    load = Mock()
    monkeypatch.setattr(flydsl_runtime, "load", load)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class Target:
        def __init__(self):
            self.return_hc_state = True
            self.config = SimpleNamespace(rms_norm_eps=1e-6, linear_conv_kernel_dim=4)
            self.layers = [
                SimpleNamespace(
                    layer_type="full_attention", fused_hc=True, forward=Mock()
                )
            ]
            self.hyper_connection_mixer = SimpleNamespace(apply_pending=Mock())

    dispatch.install_target(Target, "flydsl", batched=True)
    Target()
    original = Mock()
    layer = SimpleNamespace(
        layer_type="full_attention", fused_hc=False, forward=original
    )
    dispatch.install_draft(layer)
    assert load.call_args_list == [
        call(None, True, 0),
        call(None, True, 0, True, False),
        call(None, True, 0, True, True),
    ]
    ctx = SimpleNamespace(attn_metadata=SimpleNamespace(qsa_metadata=None))
    monkeypatch.setattr(dispatch, "get_forward_context", lambda: ctx)
    args = (torch.arange(4), torch.empty(4, 8192), None)
    assert layer.forward(*args) is original.return_value
    original.assert_called_once_with(*args, None, None)
