# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Dispatch single-request MTP3 verification in the Qwen4 W8A8 target."""

import logging
from functools import wraps

import torch
from atom.utils.forward_context import get_forward_context

from . import max_qsa_pages
from .runtime import Kernel


def _hc(module):
    return [
        module.hc_norm.weight,
        module.fused_w_cat,
        module.input_mix_weight_up.weight,
    ]


def _delta(layer, ctx, md):
    cache = ctx.kv_cache_data[f"layer_{layer.layer_idx}"]
    a = layer.linear_attn
    if cache.v_cache.dtype != torch.float32:
        return None
    d = [
        a.in_proj_ba.weight,
        a.conv1d.weight.view(8192, 4),
        a.A_log,
        a.dt_bias,
        a.norm.weight,
    ]
    c = [
        cache.k_cache,
        cache.v_cache,
        cache.replay_buf_k,
        cache.replay_buf_u,
        cache.replay_buf_g,
        md.slot_idx,
        md.num_accepted_tokens,
        md.write_pos,
    ]
    return a.in_proj_qkvz, a.out_proj, d, c


def _qsa(layer, ctx, positions, library):
    a = layer.self_attn
    idx = a.indexer
    rope = a.rotary_emb
    qsa = ctx.attn_metadata.qsa_metadata
    if (
        qsa is None
        or a.kv_format != "fp8"
        or a.index_format != "bf16"
        or a.k_cache.size(1) != 16
        or idx.index_n_heads != 4
        or idx.index_head_dim != 128
        or idx.token_topk != 2048
        or idx.compress_ratio != 4
        or rope.rotary_dim != 64
        or not rope.is_neox_style
        or not getattr(rope, "mrope_interleaved", False)
        or list(rope.mrope_section) != [11, 11, 10]
        or qsa.block_tables.size(0) != 1
        or not 1 <= qsa.block_tables.size(1) <= max_qsa_pages(library)
    ):
        return None
    md = qsa.for_tokens(4)
    pos = positions[..., :4]
    if pos.ndim == 1 or pos.size(0) == 1:
        pos = pos.expand(3, -1)
    d = [
        idx.index_qk_proj.weight,
        a.q_norm.weight,
        a.k_norm.weight,
        idx.q_layernorm.weight,
        idx.k_layernorm.weight,
        rope.cos_cache.view(-1, 32),
        rope.sin_cache.view(-1, 32),
    ]
    c = [
        a.raw_key_cache,
        a.compressed_key_cache,
        a.rope_position_cache,
        a.k_cache,
        a.v_cache,
        a.k_scale_cache,
        a.v_scale_cache,
        md.block_tables,
        md.slot_mapping,
        md.compressed_slot_mapping,
        md.logical_positions,
        pos,
    ]
    return a.qkv_proj, a.o_proj, d, c


def install(layer, library):
    original = layer.forward
    op = None
    qsa = layer.layer_type != "linear_attention"

    @wraps(original)
    def forward(positions, hidden_states, input_ids, pending=None, sp=None):
        nonlocal op

        def fallback():
            return original(positions, hidden_states, input_ids, pending, sp)

        if (
            sp is not None
            or not layer.fused_hc
            or hidden_states.shape != (4, 8192)
            or not hidden_states.is_contiguous()
        ):
            return fallback()
        ctx = get_forward_context()
        md = getattr(ctx.attn_metadata, "gdn_metadata", None)
        if (
            md is None
            or not md.replayssm
            or md.replayssm_cache_len != 16
            or md.replayssm_max_query_len != 4
            or md.num_spec_decodes != 1
            or md.num_actual_tokens != 4
            or md.num_prefills
            or md.num_decodes
            or md.replayssm_fork_slots is not None
            or md.spec_state_indices_in_tensor is not None
        ):
            return fallback()
        parts = _qsa(layer, ctx, positions, library) if qsa else _delta(layer, ctx, md)
        if parts is None:
            return fallback()
        proj, output, d, c = parts
        if op is None:
            op = Kernel(library, qsa)
            logging.getLogger(__name__).warning(
                "Mono64 %s layer %s %s",
                "QSA" if qsa else "GDN",
                layer.layer_idx,
                op.resources,
            )
        e = layer.mlp.experts
        w = [
            *_hc(layer.attn_hyper_connection),
            *_hc(layer.mlp_hyper_connection),
            proj.weight,
            proj.weight_scale.view(-1),
            output.weight,
            layer.mlp.gate.weight,
            e.w13_weight,
            e.w13_weight_scale.squeeze(-1),
            e.w2_weight,
            e.w2_weight_scale.squeeze(-1),
        ]
        # An unfused predecessor can defer its final residual injection.
        if pending is not None:
            hidden_states = layer.attn_hyper_connection.apply_pending(
                hidden_states, pending
            )
        if layer.ple is not None:
            hidden_states = layer._apply_ple(hidden_states, input_ids)
        out = torch.empty_like(hidden_states)
        scratch = torch.empty(
            op.resources["workspace"], device=out.device, dtype=torch.uint8
        )
        run = op.bind(w, d, c, hidden_states, out, scratch)
        return run(), None

    layer.forward = forward


def install_target(cls, library):
    """Only the MTP target consumes already-injected output at its final mixer."""
    init = cls.__init__

    @wraps(init)
    def initialize(model, *args, **kwargs):
        init(model, *args, **kwargs)
        if (
            not model.return_hc_state
            or model.config.rms_norm_eps != 1e-6
            or model.config.linear_conv_kernel_dim != 4
        ):
            return
        if library == "flydsl":
            # Trace once per kind before graph capture. The cached modules are
            # shared across layers, while weight packing stays layer-local.
            from .flydsl_runtime import load

            kinds = {
                layer.layer_type != "linear_attention"
                for layer in model.layers
                if layer.fused_hc
            }
            for qsa in sorted(kinds):
                load(None, qsa, torch.cuda.current_device())
        for layer in model.layers:
            install(layer, library)
        mixer = model.hyper_connection_mixer
        apply = mixer.apply_pending

        def apply_pending(x, pending):
            return x if pending is None else apply(x, pending)

        mixer.apply_pending = apply_pending

    cls.__init__ = initialize
