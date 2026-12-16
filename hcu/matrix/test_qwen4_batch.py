# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Check Qwen4 request geometry and deferred residuals for both packed orders."""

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


def test_gdn_chunk_checkpoints():
    from aiter.jit.utils.chip_info import get_gfx

    from atom.model_ops.fla_ops.chunk import (
        chunk_gated_delta_rule,
        pop_last_intermediate_states,
    )

    if get_gfx() != "gfx938":
        import pytest

        pytest.skip("The Qwen4 GDN prefill adapter targets gfx938")
    native = SimpleNamespace(chunk_gated_delta_rule=chunk_gated_delta_rule)
    _patch_gdn(native)
    lengths = (15, 80)
    total = sum(lengths)
    generator = torch.Generator(device="cuda").manual_seed(64)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=generator)

    q, k, v = [rand(1, total, 2, 128).bfloat16() for _ in range(3)]
    g = -rand(1, total, 2).abs()
    beta = rand(1, total, 2).sigmoid().bfloat16()
    h0 = rand(2, 2, 128, 128)
    cu = torch.tensor([0, 15, total], dtype=torch.int32, device="cuda")
    # Source chunks map to caller-selected destinations in a shared pool.
    destinations = torch.tensor([1, -1, 0], dtype=torch.int32, device="cuda")
    pooled = torch.zeros_like(h0)
    expected_pool = torch.zeros_like(h0)
    saved = []
    final = []
    expected = []
    options = {
        "output_final_state": True,
        "keep_intermediate_states": True,
        "use_qk_l2norm_in_kernel": True,
    }
    for i, rows, chunk_ids in (
        (0, slice(0, 15), slice(0, 1)),
        (1, slice(15, total), slice(1, 3)),
    ):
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


if __name__ == "__main__":
    test_packed_prefill()
    test_gdn_chunk_checkpoints()
    print("Qwen4 batch geometry and GDN checkpoints passed")
