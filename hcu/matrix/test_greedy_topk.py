# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Batched greedy sampling must return one ID per row, including ties."""

import torch
from compat.aiter.atom_compat.topk import topk_select


def test_low_ties():
    scores = torch.tensor([[1, 3, 3, 2], [9, 4, 0, 9]], device="cuda")
    values, ids = topk_select(scores, 1, tie="low")
    assert ids.tolist() == [[1], [0]]
    assert values.tolist() == [[3], [9]]
    values, ids = topk_select(scores, 2, tie="low")
    assert ids.tolist() == [[1, 2], [0, 3]]
    assert torch.equal(values, scores.gather(-1, ids.long()))


def test_mtp_anchor_ids():
    scores = torch.tensor([[3, 3, 1], [1, 2, 4]], dtype=torch.bfloat16, device="cuda")
    _, ids = topk_select(scores, 1, tie="low")
    tokens = torch.full((5,), -1, dtype=torch.int32, device=scores.device)
    anchors = torch.tensor([1, 4], device=scores.device)
    tokens.scatter_(0, anchors, ids.view(-1))
    assert tokens.tolist() == [-1, 0, -1, -1, 2]


def test_mtp_graph_output():
    scores = torch.tensor([[3, 3, 1], [1, 2, 4]], dtype=torch.bfloat16, device="cuda")
    out = torch.empty((2, 1), dtype=torch.int32, device=scores.device)
    _, ids = topk_select(scores, 1, tie="low", output_idx=out)
    assert ids is out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        topk_select(scores, 1, tie="low", output_idx=out)
    graph.replay()
    assert out.tolist() == [[0], [2]]
    scores.copy_(scores.flip(0))
    graph.replay()
    assert out.tolist() == [[2], [0]]


if __name__ == "__main__":
    test_low_ties()
    test_mtp_anchor_ids()
    test_mtp_graph_output()
    print("batched low-tie sampling passed")
