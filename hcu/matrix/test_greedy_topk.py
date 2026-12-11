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
    assert torch.equal(values, scores.gather(-1, ids))


if __name__ == "__main__":
    test_low_ties()
    print("batched low-tie sampling passed")
