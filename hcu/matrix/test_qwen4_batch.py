# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Check Qwen4 request geometry and deferred residuals for both packed orders."""

from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import patch

import torch
from adapter.atom_adapter.qwen4_batch import _hyper_connection, _linear, _patch_gdn
from atom.model_ops.linear import tgemm

from atom.utils import forward_context


def test_packed_prefill():
    generator = torch.Generator(device="cuda").manual_seed(938)
    dtype = torch.bfloat16
    a = torch.randn(15, 2048, dtype=dtype, device="cuda", generator=generator)
    b = torch.randn(4, 2048, dtype=dtype, device="cuda", generator=generator)
    w = torch.randn(4608, 2048, dtype=dtype, device="cuda", generator=generator)

    def project(x, x_scale=None, otype=dtype, out=None):
        return tgemm.mm(x, w, otype=otype, out=out)

    def mix(x, pending=None):
        # Encode the selected compute geometry; the residual must follow its row.
        stream = x if pending is None else x + pending[0] * pending[1]
        return stream + len(x), (stream, stream[:, :1])

    linear = _linear(project)
    hc = _hyper_connection(mix)
    for first, second in ((a, b), (b, a)):
        sizes = (len(first), len(second))
        x = torch.cat((first, second))
        ctx = SimpleNamespace(
            context=SimpleNamespace(is_prefill=True),
            attn_metadata=SimpleNamespace(hcu_request_lengths=sizes),
        )
        with patch.object(forward_context, "get_forward_context", return_value=ctx):
            assert torch.equal(linear(x), torch.cat((project(first), project(second))))
            mixed, (stream, raw) = hc(x)
            assert stream is x
            assert torch.equal(raw, x[:, :1])
            assert torch.equal(mixed, torch.cat((first + sizes[0], second + sizes[1])))
            residual = x.flip((0,))
            gate = raw.flip((0,))
            mixed, (stream, raw) = hc(x, (residual, gate))
            expected = x + residual * gate
            assert torch.equal(stream, expected)
            assert torch.equal(raw, expected[:, :1])
            assert torch.equal(
                mixed, torch.cat([r + len(r) for r in expected.split(sizes)])
            )
            ctx.attn_metadata.hcu_request_lengths = ()
            assert torch.equal(linear(x), project(x))


@torch.inference_mode()
def test_gdn_chunk_checkpoints():
    from adapter.atom_adapter import qwen4_launch

    _require_gfx938()
    # The two WY paths must write their original global state slots even
    # when several chunks from both groups alternate in the same batch.
    def run():
        for lengths in (
            (15, 80),
            (1, 4, 15),
            (48, 16),
            (15, 80, 4, 1),
            (1, 64, 63, 65),
            (80, 2, 256, 1),
            (1, 128, 3, 512),
        ):
            _check_gdn(lengths)

    model = SimpleNamespace(forward=run)
    qwen4_launch.enable(model)
    model.forward()


def _check_gdn(lengths):
    from atom.model_ops.fla_ops.chunk import (
        chunk_gated_delta_rule,
        pop_last_intermediate_states,
    )

    native = SimpleNamespace(chunk_gated_delta_rule=chunk_gated_delta_rule)
    _patch_gdn(native)
    total = sum(lengths)
    generator = torch.Generator(device="cuda").manual_seed(64)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=generator)

    q, k, v = [rand(1, total, 2, 128).bfloat16() for _ in range(3)]
    g = -rand(1, total, 2).abs()
    beta = rand(1, total, 2).sigmoid().bfloat16()
    h0 = rand(len(lengths), 2, 128, 128)
    starts = [0, *accumulate(lengths)]
    cu = torch.tensor(starts, dtype=torch.int32, device="cuda")
    chunks = [0, *accumulate((n + 63) // 64 for n in lengths)]
    destinations = torch.arange(
        chunks[-1] - 1, -1, -1, dtype=torch.int32, device="cuda"
    )
    destinations[1] = -1
    pooled = h0.new_zeros((chunks[-1], *h0.shape[1:]))
    expected_pool = torch.zeros_like(pooled)
    saved = []
    final = []
    expected = []
    options = {
        "output_final_state": True,
        "keep_intermediate_states": True,
        "use_qk_l2norm_in_kernel": True,
    }
    for i in range(len(lengths)):
        rows = slice(starts[i], starts[i + 1])
        chunk_ids = slice(chunks[i], chunks[i + 1])
        out, state = chunk_gated_delta_rule(
            q[:, rows],
            k[:, rows],
            v[:, rows],
            g[:, rows],
            beta[:, rows],
            initial_state=h0[i : i + 1],
            cu_seqlens=cu[i : i + 2] - cu[i],
            state_snapshots=(destinations[chunk_ids], expected_pool),
            **options,
        )
        expected.append(out)
        final.append(state)
        saved.append(pop_last_intermediate_states())
    buf = torch.empty_like(v)
    with patch("adapter.atom_adapter.qwen4_batch._lengths", return_value=lengths):
        out, state = native.chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            initial_state=h0,
            cu_seqlens=cu,
            o=buf,
            state_snapshots=(destinations, pooled),
            **options,
        )
    assert out.data_ptr() == buf.data_ptr()
    assert torch.equal(out, torch.cat(expected, dim=1))
    assert torch.equal(state, torch.cat(final))
    assert torch.equal(pop_last_intermediate_states(), torch.cat(saved, dim=1))
    assert torch.equal(pooled, expected_pool)


def _require_gfx938():
    from aiter.jit.utils.chip_info import get_gfx

    if get_gfx() != "gfx938":
        import pytest

        pytest.skip("The Qwen4 BF16 projection adapter targets gfx938")


@torch.inference_mode()
def test_skinny_reduction():
    from adapter.atom_adapter.qwen4_projection import _SKINNY_SHAPES, project

    _require_gfx938()
    generator = torch.Generator(device="cuda").manual_seed(300)

    def rand(*shape):
        return torch.randn(
            *shape, device="cuda", dtype=torch.bfloat16, generator=generator
        )

    for n, k in sorted(_SKINNY_SHAPES):
        weight = rand(n, k)
        for sizes in ((1,), (1, 1), (3,), (2, 1, 1), (4, 15), (15, 4)):
            x = rand(sum(sizes), k)
            expected = torch.cat([tgemm.mm(a, weight) for a in x.split(sizes)])
            assert torch.equal(project(x, weight, sizes, tgemm), expected), (n, k, sizes)


@torch.inference_mode()
def test_hyper_connection_launches():
    from adapter.atom_adapter import qwen4_launch
    from atom.model_ops.qwen4_exp.hyperconnection import Qwen4ExpHyperConnection

    _require_gfx938()
    generator = torch.Generator(device="cuda").manual_seed(938)

    def rand(*shape):
        return torch.randn(
            *shape, device="cuda", dtype=torch.bfloat16, generator=generator
        )

    class Layer:
        mix_fused = Qwen4ExpHyperConnection.mix_fused
        _mix_fused = Qwen4ExpHyperConnection._mix_fused
        hc_count = row_chunks = 4
        rows_max = 2
        fused_rank = 256
        hc_norm = SimpleNamespace(weight=rand(8192), variance_epsilon=1e-6)
        input_mix_weight_up = SimpleNamespace(weight=rand(8192, 256))

    op = Layer()
    reference = _hyper_connection(op.mix_fused)
    packed = _hyper_connection(op.mix_fused, op)

    def run():
        for sizes in (
            (4, 15), (15, 4), (1, 1), (1, 1, 1), (1, 1, 1, 1),
            (2, 1, 2), (3, 5, 6), (1, 15, 4, 5), (15, 2, 4),
            (4, 15, 1), (80, 1, 4, 15), (1, 4, 2, 15),
        ):
            with patch("adapter.atom_adapter.qwen4_batch._lengths", return_value=sizes):
                for inject in (True, False):
                    op.block_inject_weight = True if inject else None
                    op.fused_w_cat = rand(260 if inject else 256, 8192)
                    m = sum(sizes)
                    for pending in (None, (rand(m, 2048), rand(m, 4))):
                        # Repeat with new storage to catch stale launch arguments.
                        for _ in range(2):
                            x = rand(m, 8192)
                            token = qwen4_launch._cache.set(None)
                            try:
                                y, (s, r) = reference(x, pending)
                            finally:
                                qwen4_launch._cache.reset(token)
                            out, (stream, raw) = packed(x, pending)
                            assert torch.equal(y, out) and torch.equal(s, stream)
                            if inject:
                                assert torch.equal(r, raw)
                            else:
                                assert raw is r is None

    model = SimpleNamespace(forward=run)
    qwen4_launch.enable(model)
    model.forward()
    assert qwen4_launch._cache.get() is None


@torch.inference_mode()
def test_gdn_launches():
    from adapter.atom_adapter import qwen4_launch
    from atom.model_ops.fla_ops.chunk import chunk_gated_delta_rule

    _require_gfx938()
    generator = torch.Generator(device="cuda").manual_seed(66)

    def rand(*shape):
        return torch.randn(
            *shape, device="cuda", dtype=torch.bfloat16, generator=generator
        )

    def layer():
        q, k, v = (rand(1, 17, 16, 128) for _ in range(3))
        g = -rand(1, 17, 16).float().abs()
        beta = rand(1, 17, 16).sigmoid()
        return chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=rand(2, 16, 128, 128).float(),
            cu_seqlens=torch.tensor([0, 3, 17], dtype=torch.int32, device="cuda"),
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

    def run():
        return layer(), layer()

    reference = run()
    generator.manual_seed(66)
    model = SimpleNamespace(forward=run)
    qwen4_launch.enable(model)
    for (y, state), (expected, final) in zip(model.forward(), reference):
        assert torch.equal(y, expected) and torch.equal(state, final)


if __name__ == "__main__":
    test_skinny_reduction()
    test_gdn_launches()
    test_hyper_connection_launches()
    test_packed_prefill()
    test_gdn_chunk_checkpoints()
    print("Qwen4 batch geometry and GDN checkpoints passed")
