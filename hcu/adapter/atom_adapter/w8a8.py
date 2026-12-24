# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""TP1 Qwen4 INT8 layers. The checkpoint is channel-scaled and unshuffled."""

import logging
import os

import aiter
import torch
import triton
import triton.language as tl
from aiter.fused_moe import fused_moe
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.quant import per_token_quant_hip
from torch import nn

from atom.model_ops.linear import MergedReplicatedLinear
from atom.model_ops.triton_topk_softmax import triton_topk_softmax


# Use the native ABI when available and the local dense decoder on gfx938.
_decode = vars(aiter).get("moe_w8a8_decode")
if _decode is None and get_gfx() == "gfx938":
    from adapter.aiter_adapter.moe.moe_w8a8_decode import moe_w8a8_decode as _decode


def _decode_aiter(x, experts, weights, ids, quantized=None):
    if quantized is None:
        quantized = per_token_quant_hip(x.contiguous(), quant_dtype=torch.int8)
    return _decode(
        *quantized, experts.w13_weight, experts.w13_weight_scale,
        experts.w2_weight, experts.w2_weight_scale, ids, weights,
    )


def validate(config):
    hf = config.hf_config
    if (
        get_gfx() not in ("gfx936", "gfx938")
        or config.torch_dtype != torch.bfloat16
        or config.tensor_parallel_size != 1
        or config.enable_expert_parallel
        or config.online_quant_config
        or config.quant_config.quant_method
    ):
        raise ValueError(
            "Qwen4 W8A8 requires gfx936 or gfx938, BF16, TP1, no EP or online quantization"
        )
    scheme = getattr(hf, "compression_config", {}) or {}
    groups = list(scheme.get("config_groups", {}).values())
    if (
        scheme.get("quant_method") != "compressed-tensors"
        or scheme.get("format") != "int-quantized"
        or len(groups) != 1
        or getattr(hf, "ple_embedding_dtype", None) != "int8"
        or hf.hidden_size != 2048
        or hf.hc_count != 4
        or hf.hc_lowrank != 256
        or hf.ple_embed_dim != 2048
        or hf.linear_num_key_heads != 16
        or hf.linear_num_value_heads != 32
        or hf.linear_key_head_dim != 128
        or hf.linear_value_head_dim != 128
        or hf.num_experts != 256
        or hf.num_experts_per_tok != 8
        or hf.moe_intermediate_size != 512
        or hf.shared_expert_intermediate_size != 512
        or hf.num_attention_heads != 16
        or hf.num_key_value_heads != 2
        or hf.head_dim != 256
        or hf.split_ngram_parts != 128
        or not getattr(hf, "norm_topk_prob", True)
    ):
        raise ValueError("Expected Qwen4-35B-A3B W8A8 with INT8 PLE")
    for key, strategy, dynamic in (
        ("weights", "channel", False),
        ("input_activations", "token", True),
    ):
        spec = groups[0].get(key) or {}
        if (
            spec.get("num_bits") != 8
            or spec.get("type") != "int"
            or spec.get("strategy") != strategy
            or spec.get("dynamic") is not dynamic
            or spec.get("symmetric") is not True
        ):
            raise ValueError(f"Unsupported Qwen4 W8A8 {key}: {spec}")


class _CheckedModule(nn.Module):
    def process_weights_after_loading(self):
        # Generic coverage only sees the destination name, not partial writes.
        for name, param in self.named_parameters():
            missing = getattr(param, "_missing_parts", None)
            if missing:
                raise ValueError(f"Missing Qwen4 W8A8 {name} parts: {missing}")


def _param(shape, dtype, loader, parts, **options):
    p = nn.Parameter(torch.empty(shape, dtype=dtype, **options), requires_grad=False)
    p.weight_loader = loader
    p._missing_parts = set(parts)
    return p


def _copy(dst, src):
    if dst.shape != src.shape or dst.dtype != src.dtype:
        raise ValueError(
            f"Expected {dst.shape} {dst.dtype}, got {src.shape} {src.dtype}"
        )
    dst.data.copy_(src)


class Linear(_CheckedModule):
    quant_type = aiter.QuantType.per_Token
    params_dtype = torch.int8

    def __init__(self, k, n, shards=None):
        super().__init__()
        self.shards = shards
        self.weight = _param((n, k), torch.int8, self.load, shards or [None])
        self.weight_scale = _param((n, 1), torch.float32, self.load, shards or [None])

    def load(self, param, src, shard=None):
        dest = param
        if self.shards:
            start, size = self.shards[shard]
            param = param.narrow(0, start, size)
            if shard == "q":
                # [head, Q/Gate, D] -> [Gate, Q, head, D], including scales.
                q, gate = src.view(16, 2, 256, -1).unbind(1)
                src = torch.cat((gate, q)).reshape(size, -1)
        _copy(param, src)
        dest._missing_parts.remove(shard)

    def forward(self, x, otype=torch.bfloat16):
        xq, scale = per_token_quant_hip(x.contiguous(), quant_dtype=torch.int8)
        return self.from_quantized(xq, scale, otype)

    def from_quantized(self, xq, scale, otype=torch.bfloat16):
        return aiter.gemm_a8w8_CK(
            xq, self.weight, scale, self.weight_scale, dtype=otype
        )


@triton.jit
def _lookup(ids, address, scales, out, ROWS: tl.constexpr, DIM: tl.constexpr):
    i = tl.program_id(0)
    row = tl.load(ids + i).to(tl.int64)
    valid = (row >= 0) & (row < ROWS)
    col = tl.arange(0, DIM)
    base = tl.load(address).to(tl.pointer_type(tl.int8))
    value = tl.load(base + row * DIM + col, mask=valid, other=0)
    scale = tl.load(scales + row, mask=valid, other=0.0)
    tl.store(out + i * DIM + col, value.to(tl.float32) * scale)


class Table(_CheckedModule):
    def __init__(self, rows, dim, prefix):
        super().__init__()
        if rows % 128:
            raise ValueError("Qwen4 INT8 PLE requires 128 equal checkpoint shards")
        self.prefix = prefix
        self.vocab_start_idx = 0
        self.vocab_end_idx = rows
        self.weight = _param(
            (rows, dim), torch.int8, None, range(128), device="cpu", pin_memory=True
        )
        self.register_buffer(
            "address", torch.zeros(1, dtype=torch.int64), persistent=False
        )
        self.weight_scale = _param(
            (rows, 1), torch.float32, self.load_scale, range(128)
        )

    def load_shard(self, shard, start, src):
        _copy(self.weight.narrow(0, start, src.size(0)), src)
        self.weight._missing_parts.remove(shard)

    def load_scale(self, param, src, shard):
        rows = self.vocab_end_idx // 128
        _copy(param.narrow(0, shard * rows, rows), src)
        param._missing_parts.remove(shard)

    def process_weights_after_loading(self):
        from atom.model_ops.engram.host_memory import device_address

        super().process_weights_after_loading()
        self.address.fill_(device_address(self.weight.data_ptr()))
        logging.getLogger("atom").info(
            "Qwen4 INT8 PLE: %.2f GiB pinned, FP32 row scales on device",
            self.weight.nbytes / (1 << 30),
        )

    def forward(self, ids):
        out = torch.empty(
            (ids.numel(), self.weight.size(1)), device=ids.device, dtype=torch.bfloat16
        )
        if ids.numel():
            _lookup[(ids.numel(),)](
                ids.contiguous(),
                self.address,
                self.weight_scale,
                out,
                self.vocab_end_idx,
                self.weight.size(1),
                num_warps=1,
            )
        return out


def _expert_load(param, src, part=None):
    # Shared rows have their own checkpoint names and may arrive first.
    if part is None:
        _copy(param[:256], src)
    elif part == "down":
        _copy(param[256], src)
    else:
        _copy(param[256].chunk(2)[{"gate": 0, "up": 1}[part]], src)
    param._missing_parts.remove(part)


class Experts(_CheckedModule):
    # Own the shared slot: disable ATOM's per-expert checkpoint renaming.
    fuse_shared = False

    def __init__(self, config, quant_config, prefix="", fuse_shared_expert=False):
        super().__init__()
        self.gate = MergedReplicatedLinear(
            2048, [256, 1], bias=False, quant_config=None, prefix=f"{prefix}.gate"
        )
        self.experts = nn.Module()
        self.use_aiter = _decode is not None and get_gfx() == "gfx938"
        self.prefill_experts = None
        self.max_moe_rows = 512
        self.decode_experts = None
        self.segment_router = None
        if os.getenv("ATOM_HCU_QWEN4_MOE4") == "1":
            from .qwen4_moe import decode_experts

            self.decode_experts = _decode_aiter if self.use_aiter else decode_experts
        for name, n, k in (("w13", 1024, 2048), ("w2", 2048, 512)):
            parts = (None, "gate", "up") if name == "w13" else (None, "down")
            w = _param((257, n, k), torch.int8, _expert_load, parts)
            s = _param((257, n, 1), torch.float32, _expert_load, parts)
            setattr(self.experts, name + "_weight", w)
            setattr(self.experts, name + "_weight_scale", s)

    def forward(self, hidden_states, reduce_results=True):
        x = hidden_states.reshape(-1, 2048)
        weights = torch.empty((x.size(0), 9), device=x.device, dtype=torch.float32)
        ids = torch.empty_like(weights, dtype=torch.int32)
        quantized = None
        if self.segment_router is not None and x.size(0) in (1, 4):
            logits, quantized = self.segment_router(x, self.gate, ids, weights)
        else:
            logits = self.gate(x)
            ids[:, 8].fill_(256)
        if logits is not None:
            if self.use_aiter:
                aiter.topk_softmax(weights, ids[:, :8], None, logits, True, 1, "sigmoid")
            else:
                triton_topk_softmax(weights, ids[:, :8], logits, 1, renormalize=True)
        e = self.experts
        if self.decode_experts is not None and x.size(0) in (1, 4):
            return self.decode_experts(x, e, weights, ids, quantized).view_as(
                hidden_states
            )
        if self.prefill_experts is not None and (
            x.size(0) == 3 or 5 <= x.size(0) <= self.max_moe_rows
        ):
            out = self.prefill_experts(
                x, e.w13_weight, e.w13_weight_scale, e.w2_weight, e.w2_weight_scale,
                ids, weights,
            )
            if out is not None:
                return out.view_as(hidden_states)
        return fused_moe(
            x,
            e.w13_weight,
            e.w2_weight,
            weights,
            ids,
            quant_type=aiter.QuantType.per_Token,
            w1_scale=e.w13_weight_scale,
            w2_scale=e.w2_weight_scale,
        ).view_as(hidden_states)
