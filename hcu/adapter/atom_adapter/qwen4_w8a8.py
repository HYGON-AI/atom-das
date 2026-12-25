# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in Qwen4-35B compressed-tensors INT8 target and draft on gfx936 and gfx938."""

import copy
import os

from adapter.atom_adapter import posthoc


def _mono64_backend():
    enabled = os.getenv("ATOM_HCU_QWEN4_MONO64")
    if enabled is None:
        return os.getenv("ATOM_HCU_QWEN4_MONO64_LIB")
    return "flydsl" if enabled == "1" else None


def _patch(module):
    import aiter
    from aiter.jit.utils.chip_info import get_gfx

    from atom.model_ops.qwen4_exp import ple_layer

    from .w8a8 import Experts, Linear, Table, validate

    # Keep the upstream hash and shard checks. The standard embedding factory
    # now creates the pinned INT8 table, so bypass its BF16/FP8 UVA selector.
    ple_layer._host_table_available = lambda: False
    ple_layer._Qwen4ExpEmbedding = Table
    original = module.Qwen4ExpDecoderLayer.__init__
    hc4 = os.getenv("ATOM_HCU_QWEN4_HC4") == "1"

    segments = os.getenv("ATOM_HCU_QWEN4_SEGMENTS") == "1"
    if segments:
        from .qwen4_segments import check_arch, install_layer

        check_arch()

    prefill = None
    if get_gfx() == "gfx938" and os.getenv("ATOM_HCU_QWEN4_AITER_PREFILL", "1") == "1":
        prefill = vars(aiter).get("qwen4_prefill")
        if prefill is None:
            from adapter.aiter_adapter import qwen4_prefill as prefill
        from atom.model_ops.qwen4_exp.ops import qsa

        from .qwen4_prefill import install_mqa

        install_mqa(qsa, prefill)

    def init(self, atom_config, layer_type, prefix="", **kwargs):
        validate(atom_config)
        cfg = copy.copy(atom_config)
        cfg.hf_config = copy.copy(atom_config.hf_config)
        # Select the default factory on a private config. Table owns the dtype.
        cfg.hf_config.ple_embedding_dtype = None
        original(self, cfg, layer_type, prefix=prefix, **kwargs)
        if hc4 and self.fused_hc and self.attn_hyper_connection.row_chunks:
            # MTP3 verification has four rows. Each HC now runs pre + mix.
            self.attn_hyper_connection.rows_max = 4
            self.mlp_hyper_connection.rows_max = 4
        if self.ple is not None:
            self.ple.key_proj = Linear(2048, 8192)
            self.ple.value_proj = Linear(2048, 2048)
        if layer_type == "linear_attention":
            gdn = self.linear_attn
            del gdn.in_proj_qkvzba
            gdn.quantized_inputs = True
            gdn.in_proj_qkvz = Linear(
                2048, 12288, {"qkv": (0, 8192), "z": (8192, 4096)}
            )
            gdn.in_proj_ba = module.MergedColumnParallelLinear(
                2048,
                [32, 32],
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.linear_attn.in_proj_ba",
            )
            gdn.packed_modules_mapping = {
                ".in_proj_qkv": (".in_proj_qkvz", "qkv"),
                ".in_proj_z": (".in_proj_qkvz", "z"),
                ".in_proj_b": (".in_proj_ba", 0),
                ".in_proj_a": (".in_proj_ba", 1),
            }
        else:
            self.self_attn.qkv_proj = Linear(
                2048, 9216, {"q": (0, 8192), "k": (8192, 512), "v": (8704, 512)}
            )
            if prefix.startswith("mtp."):
                self.self_attn.o_proj = Linear(4096, 2048)

        if prefill is not None:
            from .qwen4_prefill import install_gdn, install_qsa

            self.mlp.prefill_experts = prefill.moe_w8a8_prefill
            self.mlp.max_moe_rows = vars(prefill).get("MAX_MOE_ROWS", 512)
            if layer_type == "linear_attention":
                install_gdn(self.linear_attn.attn.impl, prefill)
            else:
                install_qsa(self.self_attn, prefill)
        if segments:
            install_layer(self, prefix.startswith("mtp."))
        if draft and prefix.startswith("mtp."):
            from .qwen4_mono64.dispatch import install_draft

            install_draft(self)

    module.Qwen4ExpDecoderLayer.__init__ = init
    module.Qwen4ExpSparseMoeBlock = Experts
    library = _mono64_backend()
    mono64 = library and get_gfx() == "gfx938"
    jit = mono64 and library == "flydsl"
    batched = jit and os.getenv("ATOM_HCU_QWEN4_MONO64_BATCH") == "1"
    draft = jit and os.getenv("ATOM_HCU_QWEN4_MONO64_DRAFT") == "1"
    if mono64:
        from .qwen4_mono64.dispatch import install_target

        install_target(module.Qwen4ExpModel, library, batched=batched)
    cls = module.Qwen4ExpForConditionalGeneration
    if os.getenv("ATOM_HCU_QWEN4_FLYDSL_HEAD") == "1":
        from .qwen4_segments import install_head

        install_head(cls)
    # Stacked expert weights have no .weight suffix. Scales do carry a dot.
    cls.weights_mapping = {
        ".mlp.experts.gate_up_proj.weight_scale": ".mlp.experts.w13_weight_scale",
        ".mlp.experts.down_proj.weight_scale": ".mlp.experts.w2_weight_scale",
        **cls.weights_mapping,
    }
    cls.packed_modules_mapping = {
        f".mlp.shared_expert.{part}_proj.weight": (f".mlp.experts.{dest}_weight", part)
        for part, dest in (("gate", "w13"), ("up", "w13"), ("down", "w2"))
    } | cls.packed_modules_mapping
    features = ["TP1 INT8 projections", "PLE", "stacked experts"]
    if segments:
        features.append("gfx938 FlyDSL segments")
    if mono64:
        features.append("Mono64 target verification" + (" B1-4" if batched else ""))
    if draft:
        features.append("Mono64 MTP draft B1-4")
    if prefill is not None:
        features.append("prefill for FP8 QSA, GDN and W8A8 MoE")
    if hc4:
        features.append("HC4")
    if os.getenv("ATOM_HCU_QWEN4_MOE4") == "1":
        from .w8a8 import _decode

        if _decode is not None and get_gfx() == "gfx938":
            features.append("shared routing and W8A8 decode")
        else:
            features.append("ATOM W8A8 decode")
    return "Qwen4 W8A8: " + ", ".join(features)


def _patch_mtp(module):
    if os.getenv("ATOM_HCU_QWEN4_FLYDSL_HEAD") == "1":
        from .qwen4_segments import install_head

        install_head(module.Qwen4ExpMTP)

    from .w8a8 import Linear

    original = module.Qwen4ExpMultiTokenPredictor.__init__

    def init(self, atom_config):
        original(self, atom_config)
        self.fc_embedding = Linear(2048, 2048)
        self.fc_hidden = Linear(2048, 2048)

    module.Qwen4ExpMultiTokenPredictor.__init__ = init
    return "Qwen4 W8A8: quantized MTP projections"


def install():
    if os.getenv("ATOM_HCU_QWEN4_W8A8") != "1":
        return []
    return posthoc.install("atom.models.qwen4_exp", _patch) + posthoc.install(
        "atom.models.qwen4_exp_mtp", _patch_mtp
    )
