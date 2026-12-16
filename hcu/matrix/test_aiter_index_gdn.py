# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import aiter
import pytest
import torch
from adapter.atom_adapter.qwen4_prefill import _chunk, install_mqa

ops = vars(aiter).get("qwen4_prefill")
pytestmark = pytest.mark.skipif(
    ops is None or "mqa_logits" not in vars(ops) or aiter.get_gfx_runtime() != "gfx938",
    reason="requires the gfx938 index and GDN operators",
)


@pytest.mark.parametrize(
    "m,cols", [(64, 512), (208, 2048), (256, 512), (257, 513), (496, 1024), (512, 128)]
)
def test_mqa_selection(m, cols, monkeypatch):
    from atom.model_ops.qwen4_exp.ops import qsa

    torch.manual_seed(612)
    old = qsa.qsa_paged_mqa_logits
    np = (cols + 3) // 4
    q = torch.randn(m, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(np, 4, 1, 128, device="cuda", dtype=q.dtype)
    # Include tied scores and a partial page.
    k[::5] = 0
    table = torch.randperm(np, device="cuda", dtype=torch.int32)[None, :]
    args = (
        q,
        k,
        table,
        table.new_zeros(m),
        torch.arange(cols * 4 - m, cols * 4, device="cuda"),
        table.new_tensor([cols * 4]),
    )
    starts = table.new_empty(m)
    ref, count = old(*args, max_columns=cols, row_starts=starts)
    groups, width = qsa.qsa_select_paged_groups(*args, 2048, max_seq_len=cols * 4)
    hit = []

    def call(*args):
        result = ops.mqa_logits(*args)
        hit.append(result is not None)
        return result

    monkeypatch.setattr(qsa, "qsa_paged_mqa_logits", old)
    install_mqa(qsa, SimpleNamespace(mqa_logits=call))
    starts.fill_(5)
    out, v = qsa.qsa_paged_mqa_logits(*args, max_columns=cols, row_starts=starts)
    assert torch.equal(v, count) and not starts.count_nonzero()
    mask = torch.arange(cols, device="cuda")[None, :] < count[:, None]
    assert torch.equal(ref[mask], out[mask])
    got, w = qsa.qsa_select_paged_groups(*args, 2048, max_seq_len=cols * 4)
    assert w == width and torch.equal(got, groups)
    assert hit and all(hit)


@pytest.mark.parametrize("m", [125, 512])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fused", [False, True])
def test_gdn_replay(m, dtype, fused):
    if fused and "gdn_wy_output" not in vars(ops):
        pytest.skip("requires fused GDN output")
    from atom.model_ops.attention_gdn import fused_gdn_gating

    torch.manual_seed(35)

    def rand(*s):
        return torch.randn(*s, device="cuda", dtype=torch.bfloat16)

    q, k, v = [rand(1, m, h, 128) for h in (16, 16, 32)]
    a, b = rand(m, 64).chunk(2, dim=-1)
    log, bias = rand(32).float(), rand(32)
    pool = torch.randn(3, 33, 128, 128, device="cuda", dtype=dtype)
    ref = pool.clone()
    src, dst, reset = [torch.tensor([x], device="cuda") for x in (0, 1, False)]
    out = torch.empty_like(v)

    def run():
        kwargs = {"with_scores": True} if fused else {}
        prepared = ops.gdn_prepare(q, k, log, a, b, bias, **kwargs)
        assert prepared is not None
        return _chunk(
            ops,
            q,
            k,
            v,
            None,
            None,
            pool[:, :32],
            src,
            dst,
            reset,
            out,
            prepared=prepared,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    pool.copy_(ref)
    for i, j, r in [
        (0, 1, True),
        (1, 2, False),
        (2, 2, False),
        (2, 0, False),
        (0, 0, True),
    ]:
        src.fill_(i)
        dst.fill_(j)
        reset.fill_(r)
        for x in (a, b, q, k, v):
            x.normal_()
        g, beta = fused_gdn_gating(log, a, b, bias)
        y = _chunk(
            ops, q, k, v, g, beta, ref[:, :32], src, dst, reset, torch.empty_like(out)
        )
        graph.replay()
        assert torch.equal(y, result)
        assert torch.equal(ref, pool)


def test_mqa_fallback():
    original = object()
    calls = []

    def scorer(*args):
        calls.append(args[0].size(0))
        return None

    def old(*args):
        return original

    module = SimpleNamespace(
        qsa_paged_mqa_logits=old,
        envs=SimpleNamespace(ATOM_QSA_STACKED_DECODE_SCORER=True),
        qsa_flydsl_layout=SimpleNamespace(PAGE_SIZE=16),
    )
    install_mqa(module, SimpleNamespace())
    assert module.qsa_paged_mqa_logits is old
    install_mqa(module, SimpleNamespace(mqa_logits=scorer))
    q = torch.empty(512, 4, 128)
    cache = torch.empty(1, 16, 1, 128)
    args = (cache, None, None, None, None)
    run = module.qsa_paged_mqa_logits
    assert run(q[:4], *args) is original
    assert run(q, *args, allow_flydsl=True) is original
    assert run(q, *args, compressed_k_scale=cache) is original
    assert not calls
    assert run(q, *args) is original
    assert calls == [512]
