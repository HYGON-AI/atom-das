# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check bootstrap scope with the stock aiter-das package."""

import os
from types import SimpleNamespace

import pytest


def test_gemm_scope():
    from aiter import tuned_gemm as native
    from atom.model_ops import embed_head, linear
    from atom.model_ops.qwen4_exp import hyperconnection

    if hasattr(native.TunedGemm, "_bf16_solution"):
        assert linear.tgemm is native.tgemm
        return
    assert type(native.tgemm) is native.TunedGemm
    assert not hasattr(native.tgemm, "_bf16")
    assert not getattr(native.TunedGemm.mm, "__atom_compat_out__", False)
    assert not getattr(native.TunedGemm.load_best_sols, "__atom_compat__", False)
    assert linear.tgemm is embed_head.tgemm is hyperconnection.tgemm
    assert linear.tgemm is not native.tgemm
    if os.getenv("ATOM_HCU_QWEN4_W8A8") != "1":
        assert not linear.tgemm._bf16


def test_pcp_state(monkeypatch):
    from aiter.dist import parallel_state as ps

    for group, rank, size in ((None, 0, 1), (SimpleNamespace(rank_in_group=2, world_size=4), 2, 4)):
        monkeypatch.setattr(ps, "_PCP", group)
        assert ps.get_prefill_context_model_parallel_rank() == rank
        assert ps.get_prefill_context_model_parallel_world_size() == size


def test_all_reduce_alias():
    from compat.aiter.atom_compat.signature_compat import _adapt

    def reduce(x, use_new=True, open_fp8_quant=False):
        return x, open_fp8_quant

    wrapped = _adapt(reduce, {"ca_fp8_quant": False})
    assert wrapped(3, ca_fp8_quant=True) == (3, True)
    assert wrapped(3, True, True, ca_fp8_quant=None) == (3, True)
    with pytest.raises(ValueError):
        wrapped(3, True, True, ca_fp8_quant=False)
