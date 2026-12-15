# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Compare shared-expert routing with the original HCU path on gfx938."""

import pytest
import torch


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("renormalize", [True, False])
def test_shared_expert_router(dtype, renormalize):
    import aiter
    from atom.model_ops.triton_topk_softmax import triton_topk_softmax

    if (
        aiter.topk_softmax.__module__ != "aiter.ops.moe_op"
        or getattr(aiter, "get_gfx_runtime", lambda: None)() != "gfx938"
    ):
        pytest.skip("requires shared-expert routing from AITER on gfx938")
    torch.manual_seed(42)
    logits = torch.randn(4096, 257, device="cuda", dtype=dtype)
    weights = torch.empty(4096, 9, device=logits.device, dtype=torch.float32)
    ids = torch.empty(4096, 8, device=logits.device, dtype=torch.int32)
    expected, selected = torch.empty_like(weights), torch.empty_like(ids)
    aiter.topk_softmax(
        weights, ids, torch.empty_like(ids), logits, renormalize, 1, "sigmoid", None
    )
    triton_topk_softmax(expected, selected, logits, 1, None, renormalize=renormalize)
    assert torch.equal(ids, selected)
    assert torch.equal(weights, expected)
