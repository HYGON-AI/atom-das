# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4 W8A8 integration for the HCU SGLang launcher only."""

import logging
import os
import sys
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

from . import posthoc

_LOG = logging.getLogger(__name__)
_ARCH = "Qwen4ExpForConditionalGeneration"
_MODEL = "atom.plugin.sglang.models.qwen4_exp"
# The NextN wrapper normalizes its config again before registering attention.
_ARCHES = {_ARCH, "Qwen4ExpForCausalLMNextN", "Qwen4ExpMTPModel"}
_metadata = None


def _source_entry_point():
    """Expose the checkout's real entry point without installing an ATOM wheel."""
    import importlib.metadata
    import tempfile
    import tomllib

    group = "sglang.srt.plugins"
    name = "atom_sglang"
    if importlib.metadata.entry_points(group=group, name=name):
        return None
    with (Path(os.environ["ATOM_ROOT"]) / "pyproject.toml").open("rb") as file:
        target = tomllib.load(file)["project"]["entry-points"][group][name]
    tmp = tempfile.TemporaryDirectory(prefix="atom-sglang-")
    info = Path(tmp.name) / "atom.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: atom\nVersion: 0+local\n")
    (info / "entry_points.txt").write_text(f"[{group}]\n{name} = {target}\n")
    sys.path.insert(0, tmp.name)
    return tmp


def _guard_tuning(module):
    from aiter import tuned_gemm

    if not hasattr(tuned_gemm, "get_GEMM_A16W16_config"):
        module._install_gfx950_bf16_hipblaslt_bypass = lambda: None
        return "skip unavailable gfx950 GEMM tuning override"


def _patch_weights(module):
    cls = getattr(module, _ARCH)
    original = cls.load_weights

    @wraps(original)
    def load(self, *args, **kwargs):
        # The wrapper inherits packed_modules_mapping but the INT8 expert
        # loader needs the native stacked weights and scale mappings too.
        self.weights_mapping = dict(self._atom_lm.weights_mapping)
        result = original(self, *args, **kwargs)
        _LOG.info(
            "Loaded ATOM Qwen4 W8A8 with %d weight mappings", len(self.weights_mapping)
        )
        return result

    cls.load_weights = load
    return "inherit Qwen4 W8A8 expert weight mappings"


def _dense_verify(original):
    @wraps(original)
    def verify(self, *, layer_cache, bs, draft_token_num, **kwargs):
        window = layer_cache.intermediate_conv_window[0]
        # HCU keeps non-overlapping windows in the pool. Only the native
        # ATOM kernel writes a packed history. Preserve its stride checks
        # for other layouts and never change the live request state here.
        if window.ndim == 4 and window.is_contiguous() and window.stride(1) != 1:
            slots, steps, channels, width = window.shape
            if (
                slots < bs
                or steps != draft_token_num
                or width != 3
                or kwargs["mixed_blocks"].shape != (bs, steps, channels)
                or kwargs["conv_weights"].shape != (channels, width + 1)
            ):
                raise ValueError(f"Incompatible GDN verify window {tuple(window.shape)}")
            packed = window.new_empty((bs, channels, steps + width - 1))
            view = packed.unfold(2, width, 1).transpose(1, 2)
            layer_cache = SimpleNamespace(intermediate_conv_window=[view])
        else:
            view = None
        result = original(
            self, layer_cache=layer_cache, bs=bs, draft_token_num=draft_token_num, **kwargs
        )
        if view is not None:
            window[:bs].copy_(view)
        return result

    return verify


def _ensure_commit(backend, replay):
    """Check the actual method after both entry points have registered."""
    current = backend.update_mamba_state_after_mtp_verify
    if current.__module__ == replay.__name__:
        return
    # hcu_sglang can replace the method while leaving ATOM's class flag
    # set. Rewrap the current implementation so non-replay calls retain it.
    backend._atom_replayssm_commit = False
    replay.install_sglang_replayssm_commit()
    if backend.update_mamba_state_after_mtp_verify.__module__ != replay.__name__:
        raise RuntimeError("Failed to install ATOM ReplaySSM commit")
    _LOG.info("Installed ATOM ReplaySSM commit over %s", current.__qualname__)


def _register_qwen(atom_config):
    from atom.plugin import register
    from atom.plugin.sglang.patches.triton_constexpr_helpers_patch import (
        apply_triton_constexpr_helpers_patch,
    )

    arch = atom_config.hf_config.architectures[0]
    if arch not in _ARCHES:
        raise ValueError(f"The HCU Qwen4 launcher does not support {arch}")
    apply_triton_constexpr_helpers_patch()
    import sglang.srt.layers.attention.aiter_backend as backend
    from sglang.srt.layers.attention.attention_registry import register_attention_backend
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )

    from atom.plugin.sglang.attention_backend import gdn_replayssm
    from atom.plugin.sglang.attention_backend.full_attention.full_attention_backend import (
        ATOMAttnBackendForSgl,
    )

    if gdn_replayssm.replayssm_enabled():
        _ensure_commit(HybridLinearAttnBackend, gdn_replayssm)

    # The draft runner also constructs the backend directly.
    backend.AiterAttnBackend = ATOMAttnBackendForSgl

    @register_attention_backend("aiter")
    def create(runner):
        _LOG.info("Using ATOM Qwen4 attention backend %s", ATOMAttnBackendForSgl)
        return ATOMAttnBackendForSgl(runner)

    register._keep_atom_backend_for_qwen_qsa()


def install():
    global _metadata
    import aiter

    _metadata = _source_entry_point()
    for name in ("concat_and_cache_mla_seg", "fused_qk_rope_concat_and_cache_mla_seg"):
        # Avoid implicit module proxies for absent optional operators.
        vars(aiter).setdefault(name, None)
    posthoc.install("atom.plugin.sglang.patches.qwen4_exp_rocm_patch", _guard_tuning)
    posthoc.install(_MODEL, _patch_weights)

    from hcu_adapter.bootstrap import install as install_hcu

    install_hcu()
    from sglang.srt.models.registry import ModelRegistry

    cls = ModelRegistry.models.get(_ARCH)
    if getattr(cls, "__module__", None) != _MODEL:
        raise RuntimeError(f"Expected ATOM Qwen4 in the SGLang registry, got {cls!r}")

    # Import before prepare_model selects the framework to keep the lazy
    # model registry and avoid requiring unrelated DeepSeek/Kimi kernels.
    from atom.plugin import register
    from atom.plugin.sglang.attention_backend.attention_gdn import SGLangGatedDeltaNet

    register.register_ops_to_sglang = _register_qwen
    gdn = SGLangGatedDeltaNet
    gdn._spec_conv_qkv = _dense_verify(gdn._spec_conv_qkv)
