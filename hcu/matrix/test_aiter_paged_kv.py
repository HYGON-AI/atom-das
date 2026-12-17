# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Round trip a real paged writer against independent dense GQA."""

import pytest
import torch

import aiter
from aiter.ops.triton.unified_attention import unified_attention


@pytest.mark.parametrize("shuffled", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("decode", [False, True])
def test_roundtrip(shuffled, dtype, decode):
    torch.manual_seed(98)
    device = "cuda"
    pages, block, heads, d, pack = 6, 16, 2, 64, 8
    lengths = [29, 19]
    queries = [1, 1] if decode else [3, 5]
    table = torch.tensor([[4, 1], [0, 3]], device=device, dtype=torch.int32)
    slots = torch.tensor(
        [4 * block + i for i in range(16)]
        + list(range(16, 29))
        + list(range(16))
        + [48, 49, 50, -1],
        device=device,
    )
    key, value = torch.randn(2, slots.numel(), heads, d, device=device, dtype=dtype)
    flat = (pages, block, heads, d)
    kc = torch.zeros(
        (pages, heads, d // pack, block, pack) if shuffled else flat,
        device=device,
        dtype=dtype,
    )
    vc = torch.zeros(
        (pages, heads, block // pack, d, pack) if shuffled else flat,
        device=device,
        dtype=dtype,
    )
    for missing in (0, 1):
        kc.zero_()
        vc.zero_()
        kind = "bf16" if dtype == torch.bfloat16 else "fp16"
        args = key, value, kc, vc, slots, kind if shuffled and missing else "auto"
        if shuffled:
            scales = (None, 1.0) if missing == 0 else (1.0, None)
            aiter.reshape_and_cache(*args, *scales, asm_layout=True)
            k = kc.permute(0, 3, 1, 2, 4).reshape(flat)
            v = vc.permute(0, 2, 4, 1, 3).reshape(flat)
        else:
            one = torch.ones(1, device=device)
            aiter.reshape_and_cache_flash(*args, one, one)
            k, v = kc, vc
        for result, src in ((k, key), (v, value)):
            expected = torch.zeros_like(result)
            expected.view(-1, heads, d)[slots[:-1]] = src[:-1]
            assert torch.equal(result, expected)
    with pytest.raises(ValueError):
        aiter.reshape_and_cache(key, value, kc, vc, slots, "fp8", None, 1.0)
    with pytest.raises(ValueError):
        aiter.reshape_and_cache_flash(*args, None, None)
    with pytest.raises(ValueError):
        wrong = "fp16" if dtype == torch.bfloat16 else "bf16"
        aiter.reshape_and_cache(key, value, kc, vc, slots, wrong)
    q = torch.randn(sum(queries), 4, d, device=device, dtype=dtype)
    out = torch.empty_like(q)
    cu = torch.tensor([0, queries[0], sum(queries)], device=device, dtype=torch.int32)
    used = torch.tensor(lengths, device=device, dtype=torch.int32)
    if shuffled:
        with pytest.raises(ValueError, match="SHUFFLE"):
            unified_attention(
                q, kc, vc[..., :-1], out, cu, max(queries), used, max(lengths),
                d**-0.5, True, (-1, 0), table, shuffled_kv_cache=True,
            )
    for left in (-1, 0, 3):
        unified_attention(
            q,
            kc,
            vc,
            out,
            cu,
            max(queries),
            used,
            max(lengths),
            d**-0.5,
            True,
            (left, 0),
            table,
            0,
            None,
            None,
            None,
            shuffled_kv_cache=shuffled,
        )
        refs = []
        for qi, ki, vi in zip(
            q.split(queries), key[:-1].split(lengths), value[:-1].split(lengths)
        ):
            for i, token in enumerate(qi):
                stop = len(ki) - len(qi) + i + 1
                start = max(0, stop - 1 - left) if left >= 0 else 0
                keys, vals = [
                    t[start:stop].float().repeat_interleave(2, dim=1) for t in (ki, vi)
                ]
                scores = (keys * token.float()).sum(-1) * d**-0.5
                refs.append((scores.softmax(0)[..., None] * vals).sum(0))
        ref = torch.stack(refs)
        if left == 0:
            assert torch.equal(out.float(), ref)
        torch.testing.assert_close(out.float(), ref, atol=0.015, rtol=0.01)
