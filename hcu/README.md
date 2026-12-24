# hcu — the HCU adaptation layer

This adaptation layer runs the ATOM tree at the repository
root with AITER as shipped on Hygon HCU (DTK/HIP). See the
[third-party notices](../THIRD_PARTY_NOTICES.md) for the Apache-2.0 and MIT files.

The [HCU development skill (中文)](../skills/hcu-atom-dev/SKILL.md) covers
[process startup](../skills/hcu-atom-dev/references/startup.md),
[model adaptation](../skills/hcu-atom-dev/references/model-adaptation.md) and
[regression tests](../skills/hcu-atom-dev/references/validation.md).

## How it works

ATOM imports `aiter` at module scope in 228 files, and several of those imports
sit on the path of every model — even a dense one. So the adaptation happens at
**interpreter start**, when the launcher imports `bootstrap.py`.

```
hcu/bootstrap.py            installs everything, in order, once per process
hcu/compat/aiter/atom_compat/   additive shims for aiter symbols and signatures
hcu/adapter/aiter_adapter/      Triton kernels where a shim would invent numbers
hcu/adapter/atom_adapter/       patches applied after an ATOM module imports
hcu/scripts/                    serve.sh, upstream pin check, import probe
hcu/matrix/                     reference tests, eager and against sglang
hcu/patches/                    out-of-tree patches, if ever needed
```

EngineCore inherits PYTHONPATH from its parent. The Qwen4 W8A8 standalone
and SGLang launchers use private startup directories, so other clients of
the installed AITER package keep their regular environment. For other
models the original environment-wide `.pth` hook is available in dedicated
containers. See the [startup decision](docs/decisions/0002-compat-strategy.md).

## Design rules

1. **Prefer native operators.** The compatibility registry adds missing names.
   Signature adapters handle older interfaces inside the ATOM process.
2. **Limit scope.** Check signatures and capabilities for compatibility.
   Gate specialized paths on their model, device, layout and execution mode.
3. **Refuse rather than guess.** Where a missing kernel's arithmetic cannot be
   reproduced honestly, the shim raises `NotImplementedError` naming the op.
   A plausible-but-wrong tensor is the one failure mode that costs days.
4. **Check dispatch.** `aiter.__atom_compat_added__` reports startup changes
   and hook registrations. Confirm the actual implementation in the worker.

See the [Qwen4-35B W8A8 runbook](docs/runbooks/qwen4-w8a8.md) for the
opt-in INT8 PLE and MTP deployment on a single gfx936 or gfx938 card.
On gfx938, set `ATOM_HCU_QWEN4_MONO64=1` to fuse each target layer into
one cooperative kernel for single-request MTP3 verification.
[Mono64](docs/runbooks/qwen4-mono64.md) builds the FlyDSL kernels at
startup and reuses cached artifacts on subsequent runs.

For SGLang with both HCU and ATOM plugins on gfx938, use the dedicated
[Qwen4 W8A8 SGLang launcher](docs/runbooks/sglang-qwen4.md).

## Quick start

For standalone language models that support eager execution, start in a
DTK environment with Python 3.10+ and matching AITER extensions. Run from
the repository root without a global ATOM hook. Set `MODEL` to the mounted
checkpoint, `TP` to the required tensor parallel size, and `PORT` to an
available port. Select the assigned devices before starting. Use the
[model guide](../skills/hcu-atom-dev/references/model-adaptation.md) to
identify the actual model module and any required options.

```bash
(
  set -e
  export ATOM_ROOT="$(pwd -P)"
  ATOM_COMPAT_STRICT=1 python hcu/scripts/upstream.py
  export PYTHONPATH="$ATOM_ROOT/hcu/scripts/standalone:$ATOM_ROOT/hcu:$ATOM_ROOT:$ATOM_ROOT/skills/hcu-atom-dev/scripts${PYTHONPATH:+:$PYTHONPATH}"
  python -m atom_hcu_probe standalone
  bash hcu/scripts/serve.sh --model "${MODEL:?}" --tensor-parallel-size "${TP:?}" \
    --level 0 --enforce-eager --host 127.0.0.1 --port "${PORT:?}" --server-port "$PORT"
)
```

For external ATOM trees, check both the pin and the resolved module paths
as described in the [startup guide](../skills/hcu-atom-dev/references/startup.md).

## Status

| Model | Target | State |
|---|---|---|
| Qwen3-0.6B | gfx936, gfx938 | runs end to end; token-aligned with the sglang baseline |
| Qwen4-35B-A3B (W8A8, TP1) | gfx938 | standalone FP8 KV and dual-plugin SGLang BF16 KV with stock AITER |
| Qwen4-35B-A3B (BF16, TP2) | gfx938 | eager inference with a per-request projection option for mixed batches |

On gfx938, a packed Qwen4 prefill can change the BF16 projection of a prompt
when a second request changes the GEMM row count. To preserve the single-request
projection geometry, launch with `ATOM_HCU_QWEN4_REQUEST_SHAPES=1`,
`--tensor-parallel-size 2 --level 0 --enforce-eager`. The option defaults to off.

In packed prefill and one-token-per-request decode, dense projections keep
their original BLAS row counts. For selected 1–4 row BF16 shapes, including
single requests, independent rows share weight loads while retaining the
HCU skinny kernel's FP32 reduction order. Hyper-connections share row kernels
across small requests. With a single small request among two or more
larger ones, the larger requests share normalization and gating while
each GEMM retains its original row count. Packed GDN selects the WY
algorithm per request at the 64-token boundary, then updates states and
computes outputs in the original batch order. QSA and routed experts
stay packed.

On HCU Triton 3.7.0 with HIP 7.2.26365 the adapter also reuses compiled
launchers within one forward. This includes the fused MoE, activation
and sum kernels on BoltOps `0.1.0+dtk2610.2612060740.g4ef612`. Other
BoltOps versions keep their native launchers.

Run `hcu/matrix/test_qwen4_batch.py` on gfx938
after changing the Triton or AITER build to check projections, residuals
and GDN states against the original operators. The option addresses batch
sensitivity and does not guarantee equivalence to an external reference.
