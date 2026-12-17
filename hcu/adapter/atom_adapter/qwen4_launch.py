# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Reuse ATOM's Triton launches across layers of one eager Qwen4 forward."""

import sys
from contextvars import ContextVar
from functools import wraps
from importlib import import_module, metadata

import torch
import triton

_cache = ContextVar("qwen4_launch_cache", default=None)


def _key(x):
    if type(x) is int:
        return x
    if isinstance(x, torch.Tensor):
        return x.device, x.dtype, x.shape, x.stride(), x.data_ptr() % 16
    return type(x), x


class _Launch:
    def __init__(self, kernel):
        self.kernel = kernel

    def __getattr__(self, name):
        return getattr(self.kernel, name)

    def __getitem__(self, grid):
        cache = _cache.get()
        if cache is None:
            return self.kernel[grid]

        def launch(*args, **kwargs):
            key = (
                self,
                tuple(map(_key, args)),
                tuple(kwargs),
                tuple(map(_key, kwargs.values())),
            )
            entry = cache.get(key)
            if entry is None:
                compiled = self.kernel[grid](*args, **kwargs)
                names = compiled.src.fn.arg_names
                constants = {
                    names[i]: v for (i,), v in compiled.src.constants.items()
                }
                remaining = names[len(args) :]
                if any(k not in kwargs and k not in constants for k in remaining):
                    return compiled
                cache[key] = compiled, remaining, constants, {}
                return compiled

            compiled, names, constants, runners = entry
            # Re-evaluate dynamic grids with the current chunk count.
            # The compiled runner reads the current stream on every call.
            dims = grid(constants) if callable(grid) else grid
            run = runners.get(dims)
            if run is None:
                run = runners[dims] = compiled[dims + (1,) * (3 - len(dims))]
            if names:
                rest = [kwargs[k] if k in kwargs else constants[k] for k in names]
                run(*args, *rest)
            else:
                run(*args)
            return compiled

        return launch


def _enable_moe_launches():
    # Only the tested BF16 BoltOps call sites use the HCU runner ABI here.
    # Keep the installed package and its algorithms unchanged.
    from . import posthoc

    try:
        if metadata.version("boltops") != "0.1.0+dtk2610.2612060740.g4ef612":
            return
    except metadata.PackageNotFoundError:
        return

    for path, name in (
        ("moe_op", "fused_moe_kernel"),
        ("moe_activation", "activation_and_mul_kernel"),
        ("fused_moe", "moe_sum_kernel"),
    ):
        target = "boltops.fused_moe.triton." + path

        def bind(module, name=name):
            kernel = getattr(module, name, None)
            if kernel is not None and not isinstance(kernel, _Launch):
                setattr(module, name, _Launch(kernel))

        if target in sys.modules:
            bind(sys.modules[target])
        else:
            posthoc.install(target, bind)


def enable(model):
    # The HCU 3.7 launcher takes the complete JIT signature including
    # constexpr arguments. Other versions keep their native dispatch.
    if triton.__version__ != "3.7.0" or torch.version.hip != "7.2.26365":
        return
    _enable_moe_launches()
    # Outside this model's forward the original JIT launcher is used.
    for path, kernels in (
        (
            "qwen4_exp.ops.hc_fused",
            (
                "_hc_combine_norm_kernel",
                "_hc_gated_mean_tiled_kernel",
                "_hc_pre_kernel",
                "_hc_mix_kernel",
            ),
        ),
        ("qwen4_exp.ops.gated", ("_gated_pointwise_kernel", "_sigmoid_rmsnorm_kernel")),
        (
            "qwen4_exp.ops.qsa",
            (
                "_qsa_mrope_kernel",
                "_qsa_store_rows_kernel",
                "_qsa_compress_groups_kernel",
                "_qsa_paged_mqa_logits_mfma_kernel",
                "_qsa_sparse_paged_gqa_kernel",
            ),
        ),
        ("attention_gdn", ("fused_gdn_gating_kernel",)),
        ("mamba_ops.causal_conv1d", ("_causal_conv1d_fwd_kernel",)),
        ("fla_ops.l2norm", ("l2norm_fwd_kernel", "l2norm_fwd_kernel2")),
        ("fla_ops.cumsum", ("chunk_local_cumsum_scalar_kernel",)),
        ("fla_ops.chunk_scaled_dot_kkt", ("chunk_scaled_dot_kkt_fwd_kernel",)),
        ("fla_ops.solve_tril", ("merge_16x16_to_64x64_inverse_kernel",)),
        ("fla_ops.wy_fast", ("recompute_w_u_fwd_kernel",)),
        (
            "adapter.atom_adapter.qwen4_gdn",
            (
                "merge_16x16_to_64x64_inverse_kernel",
                "_fused_cumsum_kkt_kernel",
                "_fused_merge_recompute_kernel",
            ),
        ),
        ("fla_ops.chunk", ("solve_tril_16x16_kernel",)),
        ("fla_ops.chunk_delta_h", ("chunk_gated_delta_rule_fwd_kernel_h_blockdim64",)),
        ("fla_ops.chunk_o", ("chunk_fwd_kernel_o",)),
        ("adapter.atom_adapter.qwen4_projection", ("_skinny",)),
        ("adapter.aiter_adapter.moe.expert_routing", ("_route",)),
        ("adapter.aiter_adapter.norm.qk_rmsnorm", ("_dual",)),
    ):
        module = import_module(
            path if path.startswith("adapter.") else "atom.model_ops." + path
        )
        for name in kernels:
            kernel = getattr(module, name, None)
            if kernel is not None and not isinstance(kernel, _Launch):
                setattr(module, name, _Launch(kernel))

    forward = model.forward

    @wraps(forward)
    def run(*args, **kwargs):
        token = _cache.set({})
        try:
            return forward(*args, **kwargs)
        finally:
            _cache.reset(token)

    model.forward = run
