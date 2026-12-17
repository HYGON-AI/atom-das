# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Per-layer dispatch for the single-request gfx938 W8A8 prefill paths."""

import os
from functools import wraps

import torch


def install_mqa(module, ops):
    original = module.qsa_paged_mqa_logits
    scorer = vars(ops).get("mqa_logits")
    if scorer is None or getattr(original, "_hcu_mqa", False):
        return

    @wraps(original)
    def logits(
        q,
        compressed_k_cache,
        page_table,
        token_to_request,
        query_positions,
        context_lens,
        compress_ratio=4,
        score_divisor=None,
        max_columns=None,
        row_starts=None,
        allow_flydsl=False,
        compressed_k_scale=None,
    ):
        if (
            compressed_k_scale is None
            and q.size(0) >= 64
            and (q.size(0) > 256 or module.envs.ATOM_QSA_STACKED_DECODE_SCORER)
            and not (
                allow_flydsl
                and compressed_k_cache.size(1) == module.qsa_flydsl_layout.PAGE_SIZE
            )
        ):
            result = scorer(
                q,
                compressed_k_cache,
                page_table,
                token_to_request,
                query_positions,
                context_lens,
                compress_ratio,
                score_divisor,
                max_columns,
                row_starts,
            )
            if result is not None:
                return result
        return original(
            q,
            compressed_k_cache,
            page_table,
            token_to_request,
            query_positions,
            context_lens,
            compress_ratio,
            score_divisor,
            max_columns,
            row_starts,
            allow_flydsl,
            compressed_k_scale,
        )

    logits._hcu_mqa = True
    module.qsa_paged_mqa_logits = logits


def install_qsa(attention, ops):
    original = attention._attend

    @wraps(original)
    def attend(query, selected, block_tables, token_to_req, decode_reqs):
        if decode_reqs is None and attention.k_scale_cache is not None:
            out = ops.qsa_fp8_prefill(
                query,
                attention.k_cache,
                attention.v_cache,
                selected,
                block_tables,
                token_to_req,
                attention.scaling,
                attention.k_scale_cache,
                attention.v_scale_cache,
            )
            if out is not None:
                return out
        return original(query, selected, block_tables, token_to_req, decode_reqs)

    attention._attend = attend


def _chunk(ops, q, k, v, g, beta, state, src, dst, reset, out, *, prepared=None):
    """Use ATOM's triangular solve and the available WY/output backend."""
    from atom.model_ops.fla_ops import chunk

    t = q.shape[1]
    scores = None
    if prepared is None:
        q = chunk.l2norm_fwd(q.contiguous())
        k = chunk.l2norm_fwd(k.contiguous())
        g, A = chunk.fused_cumsum_kkt(g, k, beta, chunk_size=64)
    else:
        q, k, g, beta, A = prepared[:5]
        if len(prepared) == 6:
            scores = prepared[5]
    inverse = torch.empty((1, t, 32, 16), device=k.device, dtype=torch.float32)
    chunk.solve_tril_16x16_kernel[((t + 15) // 16, 32)](
        A=A,
        Ai=inverse,
        cu_seqlens=None,
        chunk_indices=None,
        T=t,
        H=32,
        BT=64,
        USE_TMA=False,
        DOT_PRECISION="ieee",
    )
    if scores is not None:
        return ops.gdn_wy_output(
            q,
            k,
            v.contiguous(),
            g,
            beta,
            A,
            inverse,
            scores,
            state,
            src,
            dst,
            reset,
            out,
        )
    w, u = chunk.fused_merge_recompute(
        k, v.contiguous(), beta, g, A, inverse, chunk_size=64
    )
    h, delta = ops.gdn_paged_state(k, w, u, g, state, src, dst, reset)
    return chunk.chunk_fwd_o(q=q, k=k, v=delta, h=h, g=g, scale=128**-0.5, o=out)


def install_gdn(impl, ops):
    from atom.model_ops import attention_gdn as gdn

    if type(impl) is not gdn.GatedDeltaNet:
        return
    original = impl.forward
    prepare = vars(ops).get("gdn_prepare") if ops is not None else None

    fused = (
        prepare is not None
        and "gdn_wy_output" in vars(ops)
        and os.getenv("ATOM_HCU_QWEN4_GDN_WY", "1") == "1"
    )

    @wraps(original)
    def forward(mixed_qkv, b, a, core_attn_out, layer_name):
        def fallback():
            return original(mixed_qkv, b, a, core_attn_out, layer_name)

        if mixed_qkv.size(0) < 64:
            return fallback()
        ctx = gdn.get_forward_context()
        md = getattr(ctx.attn_metadata, "gdn_metadata", None)
        # Do not overwrite state that another sequence or checkpoint can read.
        if (
            md is None
            or md.num_prefills != 1
            or md.num_decodes
            or md.spec_sequence_masks is not None
            or md.ssm_checkpoints is not None
            or md.keep_intermediate_states
            or md.num_actual_tokens != mixed_qkv.size(0)
            or md.non_spec_query_start_loc is None
            or md.non_spec_query_start_loc.numel() != 2
            or mixed_qkv.shape[1:] != (8192,)
            or mixed_qkv.dtype != torch.bfloat16
            or not core_attn_out.is_contiguous()
            or core_attn_out.shape != (mixed_qkv.size(0), 32, 128)
        ):
            return fallback()
        cache = ctx.kv_cache_data[f"layer_{impl.layer_num}"]
        src = md.non_spec_state_indices_in_i64
        dst = md.non_spec_state_indices_i64
        reset = md.no_initial_state
        if not ops.supports_state(cache.v_cache, src, dst, reset):
            return fallback()

        # Check eligibility before convolution mutates its own state cache.
        weight = impl.conv1d.weight.flatten(1)
        conv = cache.k_cache
        if conv.size(1) != weight.size(0):
            conv = conv.transpose(-1, -2)
        q, k, v = gdn.causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            weight,
            impl.conv1d.bias,
            activation=impl.activation,
            conv_states=conv,
            has_initial_state=md.has_initial_state,
            cache_indices=md.non_spec_state_indices_tensor,
            cache_indices_in=md.non_spec_state_indices_in_tensor,
            query_start_loc=md.non_spec_query_start_loc,
            k_dim_size=2048,
            v_dim_size=4096,
            metadata=md,
        )
        q = q.view(1, -1, 16, 128)
        k = k.view(1, -1, 16, 128)
        if fused and q.size(1) <= 512:
            prepared = prepare(q, k, impl.A_log, a, b, impl.dt_bias, with_scores=True)
        else:
            prepared = (
                prepare(q, k, impl.A_log, a, b, impl.dt_bias) if prepare else None
            )
        g = beta = None
        if prepared is None:
            g, beta = gdn.fused_gdn_gating(impl.A_log, a, b, impl.dt_bias)
        _chunk(
            ops,
            q,
            k,
            v.view(1, -1, 32, 128),
            g,
            beta,
            cache.v_cache,
            src,
            dst,
            reset,
            core_attn_out.unsqueeze(0),
            prepared=prepared,
        )
        return core_attn_out

    impl.forward = forward
