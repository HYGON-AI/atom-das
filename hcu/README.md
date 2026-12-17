# hcu — the HCU adaptation layer

This adaptation layer runs the ATOM tree at the repository
root with AITER as shipped on Hygon HCU (DTK/HIP). See the
[third-party notices](../THIRD_PARTY_NOTICES.md) for the Apache-2.0 and MIT files.

For HCU changes, see the [ATOM HCU development guide (中文)](../skills/hcu-atom-dev/SKILL.md)
for hook placement, regression tests and accuracy triage.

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
containers. See `docs/decisions/0002-compat-strategy.md`.

## Design rules

1. **Prefer native operators.** The compatibility registry adds missing names.
   Signature adapters handle older interfaces inside the ATOM process.
2. **Trigger, not policy.** Each replacement installs only when the installed
   aiter lacks what ATOM needs; it checks the signature or the capability probe
   rather than a version string.
3. **Refuse rather than guess.** Where a missing kernel's arithmetic cannot be
   reproduced honestly, the shim raises `NotImplementedError` naming the op.
   A plausible-but-wrong tensor is the one failure mode that costs days.
4. **Observable.** `aiter.__atom_compat_added__` lists exactly what was
   injected, per category.

See the [Qwen4-35B W8A8 runbook](docs/runbooks/qwen4-w8a8.md) for the
opt-in INT8 PLE and MTP deployment on a single gfx936 or gfx938 card.

For SGLang with both HCU and ATOM plugins on gfx938, use the dedicated
[Qwen4 W8A8 SGLang launcher](docs/runbooks/sglang-qwen4.md).

## Quick start

The scripts need the interpreter ATOM itself runs on (3.10+; the container has
3.12). A distribution's system `python3` is often older and will fail at the
`from __future__ import annotations` line — use the container's.

```bash
cd hcu
python scripts/upstream.py                 # which ATOM tree, and is it the pin
python scripts/import_probe.py             # what the shims resolve to
scripts/serve.sh --model <path> --tensor-parallel-size 2
```

Set `ATOM_ROOT` to run against an ATOM checkout other than the one at the
repository root; the pin check follows it.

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
