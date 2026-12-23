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
