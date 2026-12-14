# hcu — the HCU adaptation layer

This [Apache-2.0](LICENSE) adaptation layer runs the ATOM tree at the repository
root with AITER as shipped on Hygon HCU (DTK/HIP). See the
[third-party notices](../THIRD_PARTY_NOTICES.md) for changes to upstream files.

For HCU changes, see the [ATOM HCU development guide (中文)](../skills/hcu-atom-dev/SKILL.md)
for hook placement, regression tests and accuracy triage.

## How it works

ATOM imports `aiter` at module scope in 228 files, and several of those imports
sit on the path of every model — even a dense one. So the adaptation happens at
**interpreter start**, through a `.pth` file that imports `bootstrap.py`:

```
hcu/bootstrap.py            installs everything, in order, once per process
hcu/compat/aiter/atom_compat/   additive shims for aiter symbols and signatures
hcu/adapter/aiter_adapter/      Triton kernels where a shim would invent numbers
hcu/adapter/atom_adapter/       patches applied after an ATOM module imports
hcu/scripts/                    serve.sh, upstream pin check, import probe
hcu/matrix/                     reference tests, eager and against sglang
hcu/patches/                    out-of-tree patches, if ever needed
```

EngineCore is a spawned subprocess and never passes through our entrypoint, so
a `.pth` hook is the only place that covers every interpreter in the container.
`docs/decisions/0002-compat-strategy.md` explains the choice.

## Design rules

1. **Additive only.** A name aiter already provides is never replaced, so a
   newer aiter silently takes over and the shim becomes dead code.
2. **Trigger, not policy.** Each replacement installs only when the installed
   aiter lacks what ATOM needs; it checks the signature or the capability probe
   rather than a version string.
3. **Refuse rather than guess.** Where a missing kernel's arithmetic cannot be
   reproduced honestly, the shim raises `NotImplementedError` naming the op.
   A plausible-but-wrong tensor is the one failure mode that costs days.
4. **Observable.** `aiter.__atom_compat_added__` lists exactly what was
   injected, per category.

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
| Qwen4-35B-A3B (bf16, TP2) | gfx938 | loads and serves; output is not yet correct |

Qwen4's startup path is complete — RoPE (partial, mRoPE), QK RMSNorm, fused
routing, QSA probes, split-K — and each of those pieces was checked numerically
against transformers 5.19 or a reference implementation. The remaining
divergence is in the per-token path (a single-token prompt is already wrong),
not in long-context attention; `docs/` and `../work/DEVLOG.md` in the
development checkout carry the evidence.
