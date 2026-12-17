# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Preserve the single-request geometry of Qwen4 BF16 projections and GDN."""

import logging
import os
from functools import wraps

from adapter.atom_adapter import posthoc


def _eligible(config):
    import torch

    return (
        config.enforce_eager
        and config.compilation_config.level == 0
        and config.torch_dtype == torch.bfloat16
        and config.tensor_parallel_size == 2
        and not config.enable_expert_parallel
        and config.speculative_config is None
        and not getattr(config.quant_config, "quant_method", "")
        and not config.online_quant_config
    )


def _record_lengths(module):
    from aiter.jit.utils.chip_info import get_gfx

    if get_gfx() != "gfx938":
        return
    builder = module.Qwen4ExpMetadataBuilder
    original_prefill = builder.finish_prefill

    @wraps(original_prefill)
    def finish_prefill(self, batch, attn_metadata, running_bs, running_tokens):
        result = original_prefill(
            self, batch, attn_metadata, running_bs, running_tokens
        )
        count = batch.total_seqs_num_prefill
        lengths = ()
        if (
            count > 1
            and attn_metadata.qsa_metadata is not None
            and _eligible(self.model_runner.config)
        ):
            # Copy host scheduler values before it recycles its staging buffers.
            sizes = tuple(map(int, batch.num_scheduled_tokens[:count]))
            if min(sizes) > 0 and sum(sizes) == running_tokens:
                lengths = sizes
        attn_metadata.hcu_request_lengths = lengths
        return result

    builder.finish_prefill = finish_prefill
    original_decode = builder.finish_decode

    @wraps(original_decode)
    def finish_decode(
        self, batch, attn_metadata, running_bs, running_tokens, max_seqlen_q
    ):
        result = original_decode(
            self, batch, attn_metadata, running_bs, running_tokens, max_seqlen_q
        )
        sizes = ()
        if (
            running_bs > 1
            and max_seqlen_q == 1
            and running_bs == running_tokens == batch.total_tokens_num_decode
            and attn_metadata.qsa_metadata is not None
            and _eligible(self.model_runner.config)
        ):
            sizes = (1,) * running_bs
        attn_metadata.hcu_request_lengths = sizes
        return result

    builder.finish_decode = finish_decode


def _lengths(rows):
    if rows < 2:
        return ()
    from atom.utils.forward_context import get_forward_context

    ctx = get_forward_context()
    sizes = getattr(ctx.attn_metadata, "hcu_request_lengths", ())
    if sizes and sum(sizes) == rows:
        return sizes
    return ()


def _linear(original, op=None):
    import torch

    from atom.model_ops.linear import tgemm

    from .qwen4_projection import project

    @wraps(original)
    def forward(x, x_scale=None, otype=torch.bfloat16, out=None):
        if (
            x.ndim == 2
            and x.dtype == otype == torch.bfloat16
            and x_scale is None
            and out is None
        ):
            sizes = _lengths(x.shape[0])
            if op is not None and (sizes or x.shape[0] in (1, 2, 3, 4)):
                return project(x, op.weight, sizes or (len(x),), tgemm)
            if sizes:
                return torch.cat([original(rows) for rows in x.split(sizes)])
        return original(x, x_scale=x_scale, otype=otype, out=out)

    return forward


def _hyper_connection(original, op=None):
    import torch

    from atom.model_ops.qwen4_exp import hyperconnection as hc

    from .qwen4_projection import project

    def row_mix(x, pending):
        # hc_rows uses an independent grid slice per token. Its usual
        # rows_max dispatch limit applies to each request, not their sum.
        block, prev = pending if pending is not None else (None, None)
        stream, mixed, raw = hc.hc_rows(
            x,
            op.hc_norm.weight,
            op.fused_w_cat,
            op.input_mix_weight_up.weight,
            op.hc_norm.variance_epsilon,
            op.hc_count,
            op.block_inject_weight is not None,
            op.row_chunks,
            block,
            prev,
        )
        return mixed, (stream, raw)

    def gemm_mix(x, pending, sizes):
        block, prev = pending if pending is not None else (None, None)
        stream, normed = hc.hc_combine_norm(
            x,
            op.hc_norm.weight,
            op.hc_norm.variance_epsilon,
            op.hc_count,
            block,
            prev,
        )
        down = project(normed, op.fused_w_cat, sizes, hc.tgemm)
        rank = op.fused_rank
        gate = hc.scaled_silu(down[:, :rank], op.hc_count)
        up = project(gate, op.input_mix_weight_up.weight, sizes, hc.tgemm)
        mixed = hc.hc_gated_mean(normed, up, op.hc_count)
        raw = down[:, rank:] if op.block_inject_weight is not None else None
        return mixed, (stream, raw)

    def mixed_rows(x, pending, sizes):
        # One small request among BLAS requests. Remove it before the
        # rowwise work and splice all three outputs back at the same offset.
        i = next(i for i, size in enumerate(sizes) if size <= op.rows_max)
        start = sum(sizes[:i])
        stop = start + sizes[i]

        def split(t):
            if t is None:
                return None, None
            if not start:
                return t[:stop], t[stop:]
            if stop == len(x):
                return t[start:], t[:start]
            return t[start:stop], torch.cat((t[:start], t[stop:]))

        def join(short, other):
            if short is None:
                return None
            if not start:
                return torch.cat((short, other))
            if stop == len(x):
                return torch.cat((other, short))
            return torch.cat((other[:start], short, other[start:]))

        a, b = split(x)
        pa = pb = None
        if pending is not None:
            pa, pb = zip(split(pending[0]), split(pending[1]))
        ya, (ha, ra) = row_mix(a, pa)
        yb, (hb, rb) = gemm_mix(b, pb, sizes[:i] + sizes[i + 1 :])
        return join(ya, yb), (x if pending is None else join(ha, hb), join(ra, rb))

    @wraps(original)
    def mix(hyper_input, pending=None):
        sizes = _lengths(hyper_input.shape[0])
        if not sizes:
            return original(hyper_input, pending)

        if op is not None and hyper_input.shape[1] == 8192:
            if max(sizes) <= op.rows_max:
                return row_mix(hyper_input, pending)
            if min(sizes) > op.rows_max:
                return gemm_mix(hyper_input, pending, sizes)
            if len(sizes) >= 3 and sum(n <= op.rows_max for n in sizes) == 1:
                return mixed_rows(hyper_input, pending, sizes)

        # The fused row path and the two-GEMM path also select by row count.
        # Keep the deferred residual and its injection logits with their rows.
        outputs = []
        streams = []
        logits = []
        offset = 0
        for rows in hyper_input.split(sizes):
            end = offset + len(rows)
            parts = None
            if pending is not None:
                block, raw = pending
                parts = (
                    block[offset:end],
                    raw[offset:end] if raw is not None else None,
                )
            mixed, (stream, raw) = original(rows, parts)
            outputs.append(mixed)
            streams.append(stream)
            if raw is not None:
                logits.append(raw)
            offset = end
        stream = torch.cat(streams) if pending is not None else hyper_input
        return torch.cat(outputs), (stream, torch.cat(logits) if logits else None)

    return mix


def _patch_gdn(module):
    import torch
    from aiter.jit.utils.chip_info import get_gfx

    from atom.model_ops.fla_ops.chunk import (
        CHUNK_SIZE,
        pop_last_intermediate_states,
        publish_intermediate_states,
    )

    if get_gfx() != "gfx938":
        return
    from . import qwen4_gdn

    original = module.chunk_gated_delta_rule

    @wraps(original)
    def chunk(q, k, v, g, beta, *args, **kwargs):
        # This adapter handles the native ATOM prefill call in attention_gdn.
        # Short requests cross the fused-WY threshold when a neighbour raises T.
        total = q.shape[1]
        sizes = _lengths(total) if not args else ()
        cu = kwargs.get("cu_seqlens")
        if (
            not sizes
            or min(sizes) >= CHUNK_SIZE
            or cu is None
            or len(cu) != len(sizes) + 1
            or q.shape[0] != 1
            or kwargs.get("head_first")
        ):
            return original(q, k, v, g, beta, *args, **kwargs)

        output = kwargs.get("o")
        if (
            qwen4_gdn.chunk.is_amd
            and q.is_cuda
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and q.shape == k.shape
            and q.shape[-1] == v.shape[-1] == 128
            and q.shape[:2] == v.shape[:2]
            and g.shape == beta.shape == v.shape[:3]
            and g.dtype == torch.float32
            and CHUNK_SIZE == 64
            and not torch.is_grad_enabled()
            and (
                output is None
                or (
                    output.is_contiguous()
                    and output.shape == v.shape
                    and output.dtype == v.dtype
                )
            )
        ):
            return qwen4_gdn.packed(q, k, v, g, beta, sizes, kwargs)
        if total < CHUNK_SIZE:
            return original(q, k, v, g, beta, **kwargs)
        initial = kwargs.get("initial_state")
        snapshots = kwargs.get("state_snapshots")
        chunks = []
        states = []
        history = []
        offset = 0
        first_chunk = 0
        for i, length in enumerate(sizes):
            end = offset + length
            rows = slice(offset, end)
            opts = dict(kwargs)
            opts["cu_seqlens"] = cu[i : i + 2] - cu[i]
            if output is not None:
                opts["o"] = output[:, rows]
            if initial is not None:
                opts["initial_state"] = initial[i : i + 1]
            if snapshots is not None:
                # Entries are global destination slots. Slice only the source
                # chunk index so each request writes its original destinations.
                stop = first_chunk + (length + CHUNK_SIZE - 1) // CHUNK_SIZE
                opts["state_snapshots"] = (snapshots[0][first_chunk:stop], snapshots[1])
                first_chunk = stop
            result, state = original(
                q[:, rows], k[:, rows], v[:, rows], g[:, rows], beta[:, rows], **opts
            )
            if output is None:
                chunks.append(result)
            if state is not None:
                states.append(state)
            if kwargs.get("keep_intermediate_states"):
                history.append(pop_last_intermediate_states())
            offset = end
        if history:
            publish_intermediate_states(torch.cat(history, dim=1))
        if output is None:
            output = torch.cat(chunks, dim=1)
        return output, torch.cat(states) if states else None

    module.chunk_gated_delta_rule = chunk


def _patch_model(module):
    import torch
    from aiter.jit.utils.chip_info import get_gfx

    from atom.model_ops.linear import LinearBase

    if get_gfx() != "gfx938":
        return
    cls = module.Qwen4ExpModel
    original = cls.__init__

    @wraps(original)
    def init(self, atom_config, *args, **kwargs):
        original(self, atom_config, *args, **kwargs)
        if not _eligible(atom_config):
            return
        from . import qwen4_launch

        qwen4_launch.enable(self)
        for op in self.modules():
            if isinstance(op, module.Qwen4ExpHyperConnection):
                op.mix_fused = _hyper_connection(op.mix_fused, op)
            elif (
                isinstance(op, LinearBase)
                and type(op).forward is LinearBase.forward
                and op.weight.ndim == 2
                and op.weight.dtype == torch.bfloat16
            ):
                fast = op if op.runs_bf16 and op.bias is None else None
                op.forward = _linear(op.forward, fast)

        logging.getLogger("atom").info(
            "Qwen4: per-request projections enabled for eager BF16 TP2"
        )

    cls.__init__ = init


def install():
    if os.getenv("ATOM_HCU_QWEN4_REQUEST_SHAPES") != "1":
        return []
    hooks = posthoc.install("atom.model_ops.attentions.qwen4_exp_attn", _record_lengths)
    hooks += posthoc.install("atom.model_ops.attention_gdn", _patch_gdn)
    return hooks + posthoc.install("atom.models.qwen4_exp", _patch_model)
