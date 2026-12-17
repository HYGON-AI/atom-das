# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in gfx938 segments for the TP1 Qwen4 W8A8 adapter."""

import os
from functools import wraps

import torch
from aiter.jit.utils.chip_info import get_gfx

from .qwen4_flydsl import project, select_expand


def _eligible(x, w):
    return (
        x.ndim == w.ndim == 2
        and x.size(0) in (1, 4)
        and x.size(1) == w.size(1)
        and x.size(1) in (2048, 4096)
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == w.device
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 16 == w.data_ptr() % 16 == 0
    )


def _projection(op):
    original = op.forward

    @wraps(original)
    def forward(x, x_scale=None, otype=torch.bfloat16, out=None):
        if (
            x_scale is None
            and out is None
            and otype == torch.bfloat16
            and _eligible(x, op.weight)
        ):
            return project(x, op.weight)
        return original(x, x_scale=x_scale, otype=otype, out=out)

    op.forward = forward


def _gdn(op):
    original = op.forward

    @wraps(original)
    def forward(hidden_states, quantized=None):
        x = hidden_states
        w = op.in_proj_ba.weight
        if quantized is not None or w.shape != (64, 2048) or not _eligible(x, w):
            return original(x, quantized)
        ba, xq, scale = project(x, w, quant=True)
        projected = op.in_proj_qkvz.from_quantized(xq, scale)
        mixed, z = projected.split([8192, 4096], dim=-1)
        z = z.view(x.size(0), 32, 128)
        b, a = ba.chunk(2, dim=-1)
        core = op.attn(mixed, b, a, torch.empty_like(z))
        return op.out_proj(op.norm(core, z))

    op.forward = forward
    _projection(op.out_proj)


def install_layer(layer, draft):
    if layer.layer_type == "linear_attention":
        _gdn(layer.linear_attn)
    else:
        _projection(layer.self_attn.indexer.index_qk_proj)
        _index_selection(layer.self_attn)
        if not draft:
            _projection(layer.self_attn.o_proj)
    if layer.mlp.decode_experts is not None:
        if os.getenv("ATOM_HCU_QWEN4_FLYDSL_ROUTER") == "1":
            layer.mlp.segment_router = compact_router
        else:
            layer.mlp.segment_router = router


def compact_router(x, gate, ids, weights):
    from .qwen4_router import route

    if gate.weight.shape == (257, 2048) and _eligible(x, gate.weight):
        return None, route(x, gate.weight, ids, weights)
    return router(x, gate, ids, weights)


def router(x, gate, ids, weights):
    if gate.weight.shape == (257, 2048) and _eligible(x, gate.weight):
        logits, xq, scale = project(x, gate.weight, quant=True, ids=ids)
        return logits, (xq, scale)
    ids[:, 8].fill_(256)
    return gate(x), None


def _index_compatible(op, qsa, positions, rows):
    idx = op.indexer
    rope = idx.rotary_emb
    raw, keys, axes = op.raw_key_cache, op.compressed_key_cache, op.rope_position_cache
    # The compressed slot is floor(raw_slot / 4). Both caches use the
    # scheduler's pages and their inner dimensions must flatten to rows.
    return (
        axes is not None
        and op.compressed_key_scale is None
        and idx.index_n_heads == 4
        and idx.index_head_dim == 128
        and idx.compress_ratio == 4
        and idx.token_topk == 2048
        and idx.q_layernorm.variance_epsilon
        == idx.k_layernorm.variance_epsilon
        == 1.0e-6
        and rope.rotary_dim == 64
        and rope.is_neox_style
        and getattr(rope, "mrope_interleaved", False)
        and list(rope.mrope_section) == [11, 11, 10]
        and raw.dtype == keys.dtype == torch.bfloat16
        and axes.dtype == torch.int64
        and raw.shape[2:] == keys.shape[2:] == (1, 128)
        and axes.shape == (*raw.shape[:2], 1, 3)
        and raw.size(0) == keys.size(0)
        and raw.size(1) == 4 * keys.size(1)
        and all(
            t.stride(-1) == 1 and t.stride(0) == t.size(1) * t.stride(1)
            for t in (raw, keys, axes)
        )
        and all(
            t.is_contiguous() and t.dtype in (torch.bfloat16, torch.float32)
            for t in (
                rope.cos_cache,
                rope.sin_cache,
                idx.q_layernorm.weight,
                idx.k_layernorm.weight,
            )
        )
        and positions.size(-1) >= rows
        and positions.dtype in (torch.int32, torch.int64)
        and all(
            t.shape == (rows,) and t.is_contiguous() and t.dtype == torch.int64
            for t in (qsa.slot_mapping, qsa.compressed_slot_mapping)
        )
    )


def _index_selection(op):
    from atom.model_ops.qwen4_exp.ops import qsa as ops
    from atom.model_ops.qwen4_exp.qsa_attention import canonical_rope_positions
    from atom.utils.forward_context import get_forward_context

    from .qwen4_index import update

    original = op._select_tokens

    @wraps(original)
    def select(hidden_states, positions, qsa, rows=None, out=None):
        m = hidden_states.size(0)
        cache = op.compressed_key_cache
        req, pos, ctx = qsa.token_to_req, qsa.logical_positions, qsa.seq_lens
        if (
            m not in (1, 4)
            or rows is not None
            or out is not None
            or get_forward_context().context.is_prefill
            or req.dtype != torch.int32
            or ctx.dtype != torch.int32
            or pos.dtype != torch.int64
            or not ctx.numel()
            or not _index_compatible(op, qsa, positions, m)
            or ops.qsa_selection_widths(
                cache, qsa.block_tables, 2048, 4, qsa.max_seq_len
            )
            != (2048, 512, 2051)
        ):
            return original(hidden_states, positions, qsa, rows, out)
        idx = op.indexer
        src = idx.index_qk_proj(hidden_states)
        axes = canonical_rope_positions(positions[..., :m]).squeeze(1).T
        query = update(
            src,
            idx.q_layernorm.weight,
            idx.rotary_emb,
            axes,
            qsa.slot_mapping,
            op.raw_key_cache,
            op.rope_position_cache,
        )
        update(
            op.raw_key_cache,
            idx.k_layernorm.weight,
            idx.rotary_emb,
            None,
            qsa.compressed_slot_mapping,
            cache,
            op.rope_position_cache,
        )
        logits, _ = ops.qsa_paged_mqa_logits(
            query,
            cache,
            qsa.block_tables,
            req,
            pos,
            ctx,
            4,
            max_columns=2048,
        )
        return select_expand(logits, pos, req, ctx)

    op._select_tokens = select


def check_arch():
    if get_gfx() != "gfx938":
        raise ValueError("Qwen4 W8A8 FlyDSL segments require gfx938")


def install_head(cls):
    """Keep ATOM's row selection, global argmax and caller-provided buffers."""
    check_arch()
    init = cls.__init__

    @wraps(init)
    def create(self, *args, **kwargs):
        init(self, *args, **kwargs)
        head = self.lm_head
        original = head.local_logits

        @wraps(original)
        def local_logits(x, out=None):
            if (
                out is None
                and head.bias is None
                and head.weight.shape == (248320, 2048)
                and _eligible(x, head.weight)
            ):
                return project(x, head.weight)
            return original(x, out=out)

        head.local_logits = local_logits

    cls.__init__ = create
