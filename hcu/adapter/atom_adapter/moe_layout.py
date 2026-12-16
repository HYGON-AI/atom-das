# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Match BF16 expert storage to aiter-das' raw, unprepared fused_moe call."""
import inspect
from functools import wraps

from adapter.atom_adapter import posthoc


def _patch(module):
    import torch
    from aiter.jit.utils.chip_info import get_gfx

    if get_gfx() not in ("gfx936", "gfx938"):
        return None
    if "prepared" not in inspect.signature(module.fused_moe).parameters:
        return None
    from adapter.aiter_adapter.moe.layout import fused_moe

    module.fused_moe = fused_moe
    cls = module.UnquantizedFusedMoEMethod
    original = cls.process_weights_after_loading
    if getattr(original, "__atom_raw_bf16__", False):
        return None

    @wraps(original)
    def process(self, layer):
        if (
            type(self) is not cls
            or layer.w13_weight.dtype != torch.bfloat16
            or self.moe.moe_parallel_config.use_all2all_kernels
            or self.fused_experts is not None
        ):
            return original(self, layer)
        # Keep the upstream post-load steps through padding. Its final shuffle
        # packs for ROCm kernels, whereas this reader selects layout=raw.
        super(cls, self).process_weights_after_loading(layer)
        layer.w13_weight = module.atom_parameter(
            self._maybe_pad_weight(layer.w13_weight.data)
        )
        layer.w2_weight = module.atom_parameter(
            self._maybe_pad_weight(layer.w2_weight.data)
        )
        module.zero_unpacked_expert_padding(
            layer.w13_weight.data,
            layer.w2_weight.data,
            layer.intermediate_size_per_partition,
        )

    process.__atom_raw_bf16__ = True
    cls.process_weights_after_loading = process
    return "UnquantizedFusedMoEMethod: raw BF16 weights for unprepared aiter-das fused_moe"


def install():
    return posthoc.install("atom.model_ops.moe", _patch)
