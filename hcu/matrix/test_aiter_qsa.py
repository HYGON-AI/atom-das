# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Run after HCU bootstrap with the matching aiter-das checkout."""

import pytest
import torch


@pytest.mark.parametrize("fp8", [False, True])
def test_dynamic_qsa(fp8):
    from atom.model_ops.qwen4_exp.ops import qsa
    from atom.model_ops.qwen4_exp.ops.qsa_split_k import (
        _mla_decode_fwd_reduce_kernel as reduce,
    )

    if not hasattr(reduce, "__getitem__"):
        pytest.skip("requires AITER QSA reduction")
    assert qsa._kv_splits_heuristic(4, 1, 2051) > 1
    torch.manual_seed(123)
    q = torch.randn(4, 8, 256, dtype=torch.bfloat16, device="cuda")
    k, v = torch.randn(2, 512, 16, 1, 256, device=q.device, dtype=q.dtype)
    ks = vs = None
    if fp8:
        ks, vs = [t.float().abs().amax(-1) / 448 for t in (k, v)]
        k, v = [
            (t.float() / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
            for t, scale in ((k, ks), (v, vs))
        ]
    pages = torch.randperm(512, device=q.device, dtype=torch.int32).view(2, -1)
    req = pages.new_tensor([0, 1, 0, 1])
    ids = torch.arange(2051, device=q.device, dtype=torch.int32).repeat(4, 1)

    def run():
        return qsa.qsa_sparse_paged_gqa(
            q, k, v, ids, pages, req, num_decode_requests=2, k_scale=ks, v_scale=vs
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for length in (2051, 17, 0):
        ids[0, length:] = -1
        ids[1, ::3] = -1
        req.copy_(req.flip(0))
        pages.copy_(pages.roll(3, 1))
        graph.replay()
        loc = ids.clamp_min(0)
        index = (pages[req[:, None], loc // 16], loc % 16, 0)
        keys, values = [
            t.float()[index]
            if scale is None
            else t.float()[index] * scale[index][..., None]
            for t, scale in ((k, ks), (v, vs))
        ]
        score = q.float() @ keys.transpose(-1, -2) / 16
        prob = score.masked_fill(ids[:, None] < 0, -torch.inf).softmax(-1).nan_to_num()
        ref = prob @ values
        assert (out.float() - ref).norm() / ref.norm() < 0.015
        if length == 0:
            assert out[0].count_nonzero() == 0
