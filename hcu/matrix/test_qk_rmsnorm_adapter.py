# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Eager reference for ``adapter/aiter_adapter/norm/qk_rmsnorm.py``.

The upstream op does RMSNorm, an optional residual add and an optional FP8 group
quant in one launch. Only the first two are ported, so this checks those and
that the quantized forms refuse instead of inventing an FP8 scale.

Run inside the container::

    python matrix/test_qk_rmsnorm_adapter.py
"""

from __future__ import annotations

import torch

from adapter.aiter_adapter.norm.qk_rmsnorm import fused_qk_rmsnorm_group_quant


def ref(x, w, eps, gemma, residual=None):
    v = x.float()
    if residual is not None:
        v = v + residual.float()
    y = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
    y = y * ((1.0 + w.float()) if gemma else w.float())
    return y.to(x.dtype), v.to(x.dtype)


def run(name, gemma, residual, rows=37, n=256):
    torch.manual_seed(0)
    x = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, device="cuda", dtype=torch.float32).to(torch.bfloat16)
    r = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16) if residual else None
    out = torch.empty_like(x)

    # Shape and keyword names as ATOM's GemmaRMSNorm calls it.
    fused_qk_rmsnorm_group_quant(
        q=x, q_weight=w, q_epsilon=1e-6,
        q_out_unquantized=out,
        q_res_out=None, q_residual=r,
        gemma_norm=gemma,
    )
    ref_y, ref_r = ref(x, w, 1e-6, gemma, r)
    y_ok = torch.allclose(out.float(), ref_y.float(), atol=2e-2, rtol=1e-2)
    print(f"{name}: out_close={y_ok}")
    if not y_ok:
        print("  got", out[0, :4].tolist(), "\n  ref", ref_y[0, :4].tolist())
    return y_ok


def run_dual():
    """`DualRMSNormBF16`: both norms, K written through `k_out`."""
    torch.manual_seed(1)
    rows, n = 17, 128
    q = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16)
    wq = torch.rand(n, device="cuda", dtype=torch.bfloat16)
    wk = torch.rand(n, device="cuda", dtype=torch.bfloat16)
    yq = torch.empty_like(q)
    yk = torch.empty_like(k)
    fused_qk_rmsnorm_group_quant(
        q=q, q_weight=wq, q_epsilon=1e-6, q_out_unquantized=yq,
        k=k, k_weight=wk, k_epsilon=1e-6, k_out=yk,
    )
    ok = torch.allclose(yq.float(), ref(q, wq, 1e-6, False)[0].float(), atol=2e-2, rtol=1e-2)
    ok &= torch.allclose(yk.float(), ref(k, wk, 1e-6, False)[0].float(), atol=2e-2, rtol=1e-2)
    print(f"dual q+k: close={ok}")
    return ok


def run_residual_out():
    """The residual sum must come back when a buffer is supplied."""
    torch.manual_seed(2)
    rows, n = 23, 64
    x = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16)
    w = torch.rand(n, device="cuda", dtype=torch.bfloat16)
    r = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(x)
    res_out = torch.empty_like(x)
    fused_qk_rmsnorm_group_quant(
        q=x, q_weight=w, q_epsilon=1e-6, q_out_unquantized=out,
        q_residual=r, q_res_out=res_out,
    )
    ok = torch.allclose(res_out, x + r, atol=2e-2, rtol=0)
    ok &= torch.allclose(out.float(), ref(x, w, 1e-6, False, r)[0].float(), atol=2e-2, rtol=1e-2)
    print(f"residual out: close={ok}")
    return ok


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
    rows = [
        run("gemma, no residual", gemma=True, residual=False),
        run("gemma + residual", gemma=True, residual=True),
        run("plain, no residual", gemma=False, residual=False),
        run_dual(),
        run_residual_out(),
    ]

    x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    w = torch.rand(64, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(x)
    fp8 = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((4, 1), device="cuda", dtype=torch.float32)
    rows.append(
        expect_refusal(
            "FP8 group quant",
            lambda: fused_qk_rmsnorm_group_quant(
                fp8, scale, x, w, 1e-6,
                q_out_unquantized=out, group_size=128,
            ),
            "not ported",
        )
    )
    rows.append(
        expect_refusal(
            "per-token quant",
            lambda: __import__(
                "adapter.aiter_adapter.norm.qk_rmsnorm", fromlist=["x"]
            ).fused_qk_rmsnorm_per_token_quant(fp8, scale, x, w, 1e-6),
            "not ported",
        )
    )

    bad = rows.count(False)
    print("FAILS", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
