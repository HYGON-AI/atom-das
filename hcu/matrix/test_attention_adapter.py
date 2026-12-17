# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Eager reference check for ``aiter_adapter.attention.unified_attention``.

The adapter implements an op aiter also implements, so it has to be checked
against a definition rather than against expectations. Here the definition is
plain PyTorch: a causal mask over the paged cache, expanded from the same block
table the kernel reads.

Both cache orders are exercised, and the SHUFFLE tensors are *derived* from the
flash ones with the permutation the pool declares, so a wrong offset in the
kernel cannot be cancelled by a matching bug in the fixture.

Run::

    PYTHONPATH=<repo>/hcu:<repo> \\
    python matrix/test_attention_adapter.py
"""

from __future__ import annotations

import torch

from adapter.aiter_adapter.attention.unified_attention import unified_attention

HEAD_DIM = 64
NUM_Q_HEADS = 4
NUM_KV_HEADS = 2
BLOCK_SIZE = 16


def _build_cache(n_blocks: int, dtype):
    k_flat = torch.randn(n_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, device="cuda", dtype=torch.float32)
    v_flat = torch.randn(n_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, device="cuda", dtype=torch.float32)
    return k_flat, v_flat


def _to_shuffle(t: torch.Tensor, itemsize: int, is_k: bool):
    """flash [b, o, h, d] -> the pool's SHUFFLE order."""
    x = 16 // itemsize
    nb, bs, nh, hd = t.shape
    t = t.permute(0, 2, 1, 3).contiguous()  # [b, o, h, d] -> [b, h, o, d]
    if is_k:
        # [b, h, o, d] -> [b, h, d//x, o, d%x]
        return t.reshape(nb, nh, bs, hd // x, x).permute(0, 1, 3, 2, 4)
    # [b, h, o, d] -> [b, h, o//x, d, o%x]
    return t.reshape(nb, nh, bs // x, x, hd).permute(0, 1, 2, 4, 3)


def _reference(q, k_flat, v_flat, block_table, cu_q, seqused_k, scale, window_left=-1, sinks=None):
    n_seqs = cu_q.numel() - 1
    out = torch.zeros_like(q)
    for s in range(n_seqs):
        qs, qe = int(cu_q[s]), int(cu_q[s + 1])
        ctx = int(seqused_k[s]) - (qe - qs)
        blocks = block_table[s, : torch.ceil(torch.tensor((ctx + qe - qs) / BLOCK_SIZE)).int().item()]
        k = k_flat[blocks.long()].reshape(-1, NUM_KV_HEADS, HEAD_DIM)
        v = v_flat[blocks.long()].reshape(-1, NUM_KV_HEADS, HEAD_DIM)
        for t in range(qs, qe):
            p = t - qs
            kv_len = ctx + p + 1
            for h in range(NUM_Q_HEADS):
                kh = h // (NUM_Q_HEADS // NUM_KV_HEADS)
                kk = k[:kv_len, kh].float()
                vv = v[:kv_len, kh].float()
                scores = (q[t, h].float() @ kk.T) * scale
                keep = torch.ones(kv_len, dtype=torch.bool, device=q.device)
                if window_left >= 0:
                    keep = torch.arange(kv_len, device=q.device) >= (ctx + p - window_left)
                scores = scores.masked_fill(~keep, float("-inf"))
                if sinks is not None:
                    scores = torch.cat([scores, sinks[h].float().reshape(1)])
                probs = torch.softmax(scores, dim=-1)
                if sinks is not None:
                    probs = probs[:kv_len]
                out[t, h] = (probs[:, None] * vv).sum(0)
    return out


def _run_case(shuffled: bool, window_left: int, use_sinks: bool):
    torch.manual_seed(0)
    n_blocks = 8
    k_flat, v_flat = _build_cache(n_blocks, torch.bfloat16)
    k_flat, v_flat = k_flat.bfloat16(), v_flat.bfloat16()

    # two requests: 3 and 5 new tokens, each with a cached prefix
    cu = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
    # total KV length per request = cached prefix + this step's query tokens
    seqused = torch.tensor([20 + 3, 11 + 5], dtype=torch.int32, device="cuda")
    n_seqs = cu.numel() - 1
    block_table = torch.zeros(n_seqs, n_blocks, dtype=torch.int32, device="cuda")
    block_table[0] = torch.arange(n_blocks, device="cuda")
    block_table[1] = torch.arange(n_blocks, device="cuda").roll(2)

    total_q = int(cu[-1])
    q = torch.randn(total_q, NUM_Q_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(q)

    if shuffled:
        k = _to_shuffle(k_flat, 2, True)
        v = _to_shuffle(v_flat, 2, False)
    else:
        k, v = k_flat, v_flat

    sinks = torch.randn(NUM_Q_HEADS, device="cuda") if use_sinks else None
    scale = HEAD_DIM**-0.5

    unified_attention(
        q, k, v, out,
        cu_seqlens_q=cu,
        max_seqlen_q=5,
        seqused_k=seqused,
        max_seqlen_k=BLOCK_SIZE * n_blocks,
        softmax_scale=scale,
        causal=True,
        window_size=(window_left, 0) if window_left >= 0 else (-1, -1),
        block_table=block_table,
        sinks=sinks,
        shuffled_kv_cache=shuffled,
    )

    ref = _reference(q, k_flat, v_flat, block_table, cu, seqused, scale, window_left, sinks)
    err = (out.float() - ref).abs().max().item()
    label = f"shuffle={shuffled} window={window_left} sinks={use_sinks}"
    assert err < 5e-2, f"{label}: max abs err {err:.4f}"
    print(f"OK  {label}  max_abs_err={err:.5f}")


def main():
    for shuffled in (False, True):
        _run_case(shuffled, -1, False)
        _run_case(shuffled, 0, False)
    _run_case(True, 8, False)
    _run_case(True, -1, True)
    print("all attention adapter cases passed")


if __name__ == "__main__":
    main()
