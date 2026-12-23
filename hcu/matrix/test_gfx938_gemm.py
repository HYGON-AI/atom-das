# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Numerical and dispatch checks for gfx938 ATOM-local BF16 GEMM."""

import pytest
import torch

import aiter

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or aiter.get_gfx_runtime() != "gfx938",
    reason="gfx938 kernels",
)


def test_gfx938_gemm_guard(monkeypatch):
    from adapter.aiter_adapter import tuned_gemm as mod

    ge = mod.TunedGemm()
    ge._bf16 = {
        (1, 4, 8192): ("rocblas", 24178, ""),
        (512, 260, 8192): ("hipblaslt", 21600, "stale"),
    }
    monkeypatch.setattr(ge, "_ensure_extensions", lambda: None)
    monkeypatch.setattr(mod, "_matching_rocblas", lambda: False)
    monkeypatch.setattr(mod, "getHipblasltKernelName", lambda i: "incompatible")
    assert ge._bf16_solution(1, 4, 8192) is None
    assert ge._bf16_solution(512, 260, 8192) is None
    assert ge._bf16_solution(2, 4, 8192) is None
    monkeypatch.setenv("AITER_GFX938_BF16_GEMM", "0")
    assert not mod.TunedGemm()._bf16


@pytest.mark.parametrize(
    "shape", [(1, 4, 8192), (4, 8192, 256), (512, 260, 8192), (512, 257, 2048)]
)
def test_gfx938_table(shape):
    from adapter.aiter_adapter.tuned_gemm import TunedGemm

    ge = TunedGemm()
    if not ge._bf16:
        pytest.skip("requires gfx938 BF16 tuning build")
    m, n, k = shape
    torch.manual_seed(532)
    x, w = [torch.randn(t, k, device="cuda", dtype=torch.bfloat16) for t in (m, n)]
    spec = ge._bf16_solution(m, n, k)
    if spec is None:
        pytest.skip("requires matching BLAS library")
    assert ge.solMap[spec[0]] == ge._bf16[shape][0]
    out = x.new_empty(m, n * 2)[:, ::2]
    assert ge.mm(x, w, out=out) is out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = ge.mm(x, w)
    for _ in range(3):
        x.normal_()
        graph.replay()
        ref = x.float() @ w.float().T
        assert (ref - y).norm() / ref.norm() < 0.004
        assert (ref - y).abs().amax() / ref.abs().amax() < 0.01
        assert torch.equal(y, ge.mm(x, w))


@pytest.mark.parametrize(
    "shape", [(512, 260, 8192), (496, 260, 8192), (512, 257, 2048), (16, 640, 2048)]
)
@torch.inference_mode()
def test_prefill_vs_capture(shape, monkeypatch):
    from adapter.aiter_adapter.tuned_gemm import TunedGemm, _matching_rocblas

    ge = TunedGemm()
    m, n, k = shape
    spec = ge._bf16_solution(*shape)
    if spec is None or not ge._direct_prefill or not _matching_rocblas():
        pytest.skip("requires the tuned gfx938 ROCm build")
    x = torch.randn(1, m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.nn.Parameter(
        torch.randn(n, k, device="cuda", dtype=x.dtype), requires_grad=False
    )
    expected = 23730 if n == 260 else spec[1]
    calls = []
    route = ge._prefill_rocblas

    def record(*args):
        op, idx = route(*args)
        calls.append(idx)
        return op, idx

    monkeypatch.setattr(ge, "_prefill_rocblas", record)
    ge.mm(x, w)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = ge.mm(x, w)
    assert calls == [expected]
    for _ in range(3):
        x.normal_()
        graph.replay()
        assert torch.equal(ge.mm(x, w), captured)
    assert calls == [expected] * 4
    monkeypatch.setenv("AITER_GFX938_EAGER_PREFILL", "0")
    assert not TunedGemm()._direct_prefill


@torch.inference_mode()
def test_prefill_torch_skips_rocblas(monkeypatch):
    from adapter.aiter_adapter.tuned_gemm import TunedGemm

    ge = TunedGemm()
    if not ge._direct_prefill or ge._bf16_solution(16, 4, 8192) != (0, 0):
        pytest.skip("requires the tuned gfx938 torch entry")
    x = torch.randn(16, 8192, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(4, 8192, device=x.device, dtype=x.dtype)
    monkeypatch.setattr(
        ge, "_prefill_rocblas", lambda *a: pytest.fail("unexpected route")
    )
    assert torch.equal(ge.mm(x, w), torch.nn.functional.linear(x, w))


def test_gemm_out(tmp_path, caplog):
    from adapter.aiter_adapter.tuned_gemm import TunedGemm

    gemm = TunedGemm()
    table = tmp_path / "stale.csv"
    table.write_text(
        "M,N,K,bias,dtype,outdtype,scaleAB,libtype,solidx,kernelName\n"
        "15,128,256,False,torch.bfloat16,torch.bfloat16,False,hipblaslt,0,stale\n"
    )
    gemm.tune_path = str(table)
    w = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
    for shape in ((15, 256), (1, 256), (2, 8, 256)):
        x = torch.randn(*shape, device=w.device, dtype=w.dtype)
        bias = torch.randn(128, device=w.device, dtype=w.dtype)
        out = x.new_empty(*shape[:-1], 256)[..., ::2]
        assert gemm.mm(x, w, bias, out=out) is out
        assert gemm.mm(x, w, out=None).shape == out.shape
        ref = torch.nn.functional.linear(x.float(), w.float(), bias.float())
        assert (out.float() - ref).norm() / ref.norm() < 0.01
        for bad in [out[..., :1], out.float()]:
            with pytest.raises(ValueError):
                gemm.mm(x, w, bias, out=bad)
    assert not gemm.solids
    assert "aiter tuned GEMM table does not match" in caplog.text


def test_gemm_fp8_out():
    from adapter.aiter_adapter.tuned_gemm import TunedGemm

    gemm = TunedGemm()
    if gemm.arch != "gfx938":
        pytest.skip("FP8 check for gfx938")
    torch.manual_seed(19)
    x = torch.randn(16, 256, device="cuda").to(torch.float8_e4m3fn)
    w = torch.randn(128, 256, device="cuda").to(x.dtype)
    sa, sb = [torch.tensor([scale], device=x.device) for scale in (0.25, 0.5)]
    buf = torch.empty(16, 128, dtype=torch.bfloat16, device=x.device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert gemm.mm(x, w, otype=buf.dtype, scale_a=sa, scale_b=sb, out=buf) is buf
        torch.cuda.current_stream().synchronize()
    ref = (x.float() * sa) @ (w.float() * sb).T
    assert (buf.float() - ref).norm() / ref.norm() < 0.01


@torch.inference_mode()
def test_qwen4_small_vocab_gemm(monkeypatch):
    from adapter.aiter_adapter.tuned_gemm import TunedGemm

    ge = TunedGemm()
    if not ge._bf16:
        pytest.skip("requires gfx938 BF16 tuning build")
    torch.manual_seed(938)
    w = torch.randn(248320, 2048, dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(
        ge, "apply_skinny", lambda *args: pytest.fail("unexpected row-wise GEMV")
    )
    for m in (1, 2, 3, 4):
        x = w.new_empty((1, m, 2048)).normal_()
        out = w.new_empty((1, m, w.size(0) * 2))[..., ::2]
        assert ge.mm(x, w, out=out) is out
        torch.testing.assert_close(out, ge.mm(x[0], w).unsqueeze(0), rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = ge.mm(x, w)
        x.normal_()
        graph.replay()
        ref = x.float() @ w.float().T
        assert y.shape == ref.shape and y.is_contiguous()
        assert (ref - y).norm() / ref.norm() < 0.004
        assert torch.equal(y, ge.mm(x, w))
