# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Eager reference for ``adapter/aiter_adapter/moe/topk_softmax.py``.

Covers the three routing arguments aiter-das does not have, against a plain
PyTorch reference:

* top-k selection with ties resolved to the lowest expert id;
* ``renormalize`` True (divide by the k winners' mass) and False (divide by the
  whole row);
* fused shared experts: trailing columns sigmoid-scored into
  ``weights[:, K:]`` and excluded from routing;
* ``num_valid_rows``: rows at or past it come out zeroed with id -1.

Run inside the container::

    python matrix/test_topk_softmax_adapter.py
"""

from __future__ import annotations

import torch

from adapter.aiter_adapter.moe.topk_softmax import topk_softmax


def reference(logits, k, renorm, shared, valid):
    routed = logits[:, : logits.shape[1] - shared].float()
    top = torch.topk(routed, k, dim=-1, largest=True, sorted=False)
    w = torch.exp(top.values - routed.max(dim=-1, keepdim=True).values)
    denom = w.sum(-1, keepdim=True) if renorm else torch.exp(
        routed - routed.max(dim=-1, keepdim=True).values
    ).sum(-1, keepdim=True)
    w = w / denom
    ids = top.indices.int()
    if shared:
        sh = torch.sigmoid(logits[:, logits.shape[1] - shared:].float())
        w = torch.cat([w, sh], dim=-1)
    if valid is not None:
        # Only the routed part is padding-sensitive: the kernel writes the
        # shared-column sigmoid on every row, padded or not.
        pad = torch.arange(logits.shape[0], device=logits.device) >= valid
        w[:, :k] = w[:, :k].masked_fill(pad[:, None], 0.0)
        ids = ids.masked_fill(pad[:, None], -1)
    return w, ids


def run(name, tokens, experts, k, renorm, shared=0, valid=None, dtype=torch.bfloat16):
    torch.manual_seed(0)
    logits = torch.randn(tokens, experts, device="cuda", dtype=dtype)
    ids = torch.empty((tokens, k), dtype=torch.int32, device="cuda")
    w = torch.empty((tokens, k + shared), dtype=torch.float32, device="cuda")
    tei = torch.empty((tokens, k), dtype=torch.int32, device="cuda")
    valid_t = None if valid is None else torch.tensor(valid, dtype=torch.int32, device="cuda")

    topk_softmax(
        w, ids, tei, logits, renorm,
        num_fused_shared_experts=shared,
        fused_shared_experts_scoring_func="sigmoid" if shared else None,
        num_valid_rows=valid_t,
    )

    ref_w, ref_ids = reference(logits, k, renorm, shared, valid)
    # Order within a row is not part of the contract; compare as sets.
    ok_ids = True
    for r in range(tokens):
        padded = valid is not None and r >= valid
        want = [-1] * k if padded else set(ref_ids[r].tolist())
        got = ids[r].tolist()
        ok_ids &= got == [-1] * k if padded else set(got) == want
    close_w = torch.allclose(w, ref_w, atol=2e-2, rtol=0)
    print(f"{name}: ids_equal={ok_ids} weights_close={close_w}")
    if not close_w:
        print("  got", w[0].tolist(), "\n  ref", ref_w[0].tolist())
    return ok_ids and close_w


def expect_refusal(name, fn, needle):
    try:
        fn()
    except NotImplementedError as exc:
        ok = needle in str(exc)
        print(f"{name}: refused={'yes' if ok else 'wrong message'} ({str(exc).splitlines()[0]})")
        return ok
    print(f"{name}: NOT refused")
    return False


def main() -> int:
    results = [
        run("plain renorm", 64, 128, 8, True),
        run("plain no-renorm", 64, 128, 8, False),
        # The kernel's expert loop is a tl.arange over the routed experts, so
        # that count must stay a power of two once the shared ones are split off.
        run("shared=4 renorm", 64, 132, 8, True, shared=4),
        run("num_valid_rows=40", 64, 128, 8, True, valid=40),
        run("shared=4 + valid + no-renorm", 64, 132, 8, False, shared=4, valid=40),
        run("fp32", 32, 256, 6, True, dtype=torch.float32),
    ]

    logits = torch.randn(8, 132, device="cuda", dtype=torch.bfloat16)
    ids = torch.empty((8, 8), dtype=torch.int32, device="cuda")
    w = torch.empty((8, 8), dtype=torch.float32, device="cuda")
    results.append(
        expect_refusal(
            "scoring_func='softmax'",
            lambda: topk_softmax(w, ids, None, logits, True, 4, "softmax"),
            "only implements sigmoid",
        )
    )
    results.append(
        expect_refusal(
            "weights too narrow for shared",
            lambda: topk_softmax(w, ids, None, logits, True, 4, "sigmoid"),
            "out of bounds",
        )
    )
    results.append(
        expect_refusal(
            "k > routed experts",
            lambda: topk_softmax(
                torch.empty((8, 130), dtype=torch.float32, device="cuda"),
                torch.empty((8, 130), dtype=torch.int32, device="cuda"),
                None, logits, True, 4, "sigmoid",
            ),
            "exceeds the",
        )
    )

    bad = results.count(False)
    print("FAILS", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
