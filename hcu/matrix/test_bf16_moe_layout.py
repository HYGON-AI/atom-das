# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the unquantized weight loader and its aiter-das reader together."""
from types import SimpleNamespace

import torch
import torch.nn.functional as F


@torch.inference_mode()
def test_raw_bf16_experts():
    from aiter.fused_moe import fused_moe
    from atom.model_ops.moe import UnquantizedFusedMoEMethod

    torch.manual_seed(372)
    experts, hidden, physical, logical = 9, 2048, 256, 250
    # A full TP shard with nonzero padding, as in dummy initialization.
    def weights(*dims):
        return torch.randn(dims, device="cuda", dtype=torch.bfloat16) * 0.02

    w13 = weights(experts, 2 * physical, hidden)
    w2 = weights(experts, hidden, physical)
    layer = torch.nn.Module()
    layer.w13_weight = torch.nn.Parameter(w13.clone(), requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(w2.clone(), requires_grad=False)
    layer.intermediate_size_per_partition = logical
    parallel = SimpleNamespace(use_all2all_kernels=False, use_mori_kernels=False)
    method = UnquantizedFusedMoEMethod(SimpleNamespace(moe_parallel_config=parallel))
    method.process_weights_after_loading(layer)

    x = weights(2, hidden)
    probs, ids = torch.randn(2, experts, device="cuda").softmax(-1).topk(8)
    actual = fused_moe(x, layer.w13_weight, layer.w2_weight, probs, ids.int())
    reference = torch.zeros_like(actual, dtype=torch.float32)
    for row in range(x.shape[0]):
        for score, expert in zip(probs[row], ids[row]):
            gate, up = F.linear(x[row].float(), w13[expert].float()).chunk(2)
            intermediate = F.silu(gate[:logical]) * up[:logical]
            reference[row] += score * F.linear(intermediate, w2[expert, :, :logical].float())
    relative_error = (actual.float() - reference).norm() / reference.norm()
    assert relative_error < 0.02, relative_error.item()


if __name__ == "__main__":
    test_raw_bf16_experts()
    print("BF16 MoE weight layout and padded expert reference agree")
