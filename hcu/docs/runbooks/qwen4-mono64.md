# Qwen4 W8A8 target verification on gfx938

Mono64 runs one cooperative kernel per target decoder layer for
Qwen4-35B-A3B W8A8. One request contributes four rows, one anchor and three
MTP proposals. Each layer consumes and returns four BF16 residual streams
per row, stored as a contiguous `[4, 8192]` tensor. GDN and QSA have separate
kernels. Both include the two hyper-connections (HC), attention, routing,
eight routed experts, the shared expert and both residual injections.

This is an opt-in path for standalone ATOM, TP1 without EP, on a 64-CU
gfx938 with wave64. Start with the checkpoint, tokenizer and pinned-memory
requirements in the [W8A8 runbook](qwen4-w8a8.md). Use FP8 KV with 16-token
pages, BF16 index and draft KV, a 16-entry ReplaySSM history, and at most
8192 tokens. PLE, state cursor commits, the final mixer, vocabulary projection,
draft model, prefill and sampling run outside the cooperative kernel.
Keep the nine-route down projection loop rolled. Full unrolling on some
clang-22 builds increases VGPR usage without changing CTA residency.

## Enable FlyDSL JIT

From the repository root, set `VIEW` to the model view and `CARD` to an
idle physical device. On an existing W8A8 deployment, the only additional
switch is `ATOM_HCU_QWEN4_MONO64=1`. No separate build step is required.

```bash
export ROCR_VISIBLE_DEVICES="${CARD:?select an idle gfx938}"
export ATOM_HCU_QWEN4_MONO64=1
```

During target initialization the worker traces GDN and QSA before graph
capture. FlyDSL compiles missing artifacts and reuses its disk cache
across restarts. With DTK 26.10 and FlyDSL `0.5.4+hcu.53a25b68`, the default
cache is under `~/.flydsl/cache`. Set `FLYDSL_RUNTIME_CACHE_DIR` before
startup to use a persistent, trusted, writable directory across containers.
A cache hit still traces the kernel to derive the key from the IR, target
and compiler settings. Look for `Mono64 FlyDSL JIT` and `cache=miss`,
`cache=hit` or `cache=disabled` in the worker log.

The worker extracts the device code with ATOM's Mono reader, loads it
from memory, and checks cooperative residency. All layers of a given
kind on the device share that module. Each layer packs its own weights
during eager warmup. Restart after a code or weight change.

### Optional standalone check

```bash
for layer in 0 3; do
  PYTHONPATH="$PWD/hcu:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
    python hcu/matrix/check_qwen4_mono64.py "${VIEW:?}" --layer "$layer"
done
```

The [layer check](../../matrix/check_qwen4_mono64.py) loads real weights and
uses seeded synthetic activations and caches. It compares against a PyTorch
reference and checks graph replay, negative slots, noncontiguous pages,
ReplaySSM updates and the QSA selection boundary. Timings reuse fixed
addresses. The reported expert IDs can differ from the reference near
routing ties. Check decoded answers and acceptance with representative
requests before drawing conclusions about accuracy or latency.

## Serve and verify dispatch

Keep the Mono64 switch set. Enable the existing segments for the draft
and for batches outside the Mono64 path.

```bash
export ATOM_ROOT="$PWD" ATOM_LOADER_NUM_THREADS=4
export ATOM_HCU_QWEN4_W8A8=1 ATOM_HCU_QWEN4_HC4=1
export ATOM_HCU_QWEN4_SEGMENTS=1 ATOM_HCU_QWEN4_FLYDSL_QSA=1
export ATOM_HCU_QWEN4_MOE4=1 ATOM_QSA_DRAFT_KV_BF16=1
bash hcu/scripts/serve.sh --model "$VIEW" --served-model-name qwen4-35b-a3b \
  --tensor-parallel-size 1 --kv_cache_dtype fp8 --index_cache_dtype bf16 \
  --level 0 --cudagraph-mode FULL --cudagraph-capture-sizes '[1]' \
  --method mtp --num-speculative-tokens 3 --max-model-len 8192 \
  --max-num-batched-tokens 512 --max-num-seqs 1 --gpu-memory-utilization 0.65 \
  --host 127.0.0.1 --port 19487 --server-port 19487
```

Check the worker logs for `Mono64 GDN layer` and `Mono64 QSA layer`
with resources for 30 GDN and 10 QSA layers. The FlyDSL path reports
`'backend': 'FlyDSL'` in the resource dictionary. The upstream gfx950 Mono
switch is independent. To compare with segments, set
`ATOM_HCU_QWEN4_MONO64=0` and restart with the same options.

The [dispatcher](../../adapter/atom_adapter/qwen4_mono64/dispatch.py)
wraps the MTP target after model construction. It reuses the previous
forward for unsupported batches, sequence parallelism, forked replay slots
and incompatible attention metadata. A pending contribution from a previous
layer is applied once before PLE. A completed Mono64 layer passes no pending
contribution to its successor. Once selected, a bad ABI, failed residency
check or launch error raises an exception. Retrying after state writes could
update a cache twice.

### Multiple requests

For four concurrent requests, use `--max-num-seqs 4`,
`--cudagraph-capture-sizes '[1,2,3,4]'` and
`--max-num-batched-tokens 4096`. The 96 GB validation setup used
`--gpu-memory-utilization 0.85` and `--no-enable_prefix_caching`.
MTP3 verification at batch sizes 2, 3 and 4 uses the existing batched
layers with 8, 12 and 16 rows. A single remaining request can run Mono64.

The [W8A8 optimizations](qwen4-w8a8.md) for the vocabulary projection
and MoE also run when Mono64 is off. To isolate the cooperative kernel,
compare the same revision with the switch on and off. To measure
concurrent latency, include requests arriving while others decode.
Their prefill work can delay token delivery for those active requests.

## Optional prebuilt backends

When `ATOM_HCU_QWEN4_MONO64` is unset, the legacy
`ATOM_HCU_QWEN4_MONO64_LIB` selects prebuilt FlyDSL objects or a HIP C++
library. With both variables unset, Mono64 is off. An explicit `1` or `0`
takes precedence over the library. Use only trusted artifacts from the
same checkout. Pass the library setting as the second positional argument
to the standalone check to test that backend.

```bash
unset ATOM_HCU_QWEN4_MONO64
P=hcu/adapter/atom_adapter/qwen4_mono64
OBJ=$(mktemp -d)
for kind in gdn qsa; do
  ROCR_VISIBLE_DEVICES="" FLYDSL_GPU_ARCH=gfx938 \
    PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
    python "$P/flydsl_layer.py" "$OBJ" "$kind"
done
export ATOM_HCU_QWEN4_MONO64_LIB="flydsl:$OBJ"
```

For HIP C++ with the original weight layout, use the same `P` and `OBJ`
and replace the FlyDSL build and export with these commands.

```bash
hipcc -std=c++17 -O3 -fPIC -shared --offload-arch=gfx938 \
  -x hip "$P/mono.hip" -o "$OBJ/mono64.so"
export ATOM_HCU_QWEN4_MONO64_LIB="$OBJ/mono64.so"
```

## Grid and memory contract

The host checks device capabilities, static LDS and occupancy before
launching 64 blocks of 1024 threads on the current stream. Block IDs are
logical. The grid must be able to reside concurrently. Use the cooperative
HIP launch APIs even during capture. Every block reaches each grid barrier,
including blocks with no work in a given stage. Exchange data across blocks
through the layer workspace. Reuse LDS only after a block barrier.

| Backend | Layer | Grid barriers | Static LDS (B) | Workspace (B) |
|---|---|---:|---:|---:|
| FlyDSL | GDN | 16 | 65,536 | 429,040 |
| FlyDSL | QSA | 18 | 65,536 | 536,608 |
| HIP C++ | GDN | 19 | 32,864 | 429,040 |
| HIP C++ | QSA | 20 | 54,464 | 536,608 |

FlyDSL stages the four HC inputs in 64 KiB of LDS. It packs static BF16
weights before graph capture and retains raw weights for prefill and
fallback. Budget an additional 1.33 GiB across 40 layers. Each kernel
instance belongs to one layer. Recreate the runtime and recapture after
any weight update, including in-place updates.

| FlyDSL stage | Blocks and dependencies |
|---|---|
| HC | 16 blocks normalize row/stream pairs. Then 33 run the down projection and 32 run the up projection. |
| First quantization | Blocks 0–3 quantize rows. Blocks 4–7 run GDN BA or 4–43 run the QSA index projection from the same BF16 input. |
| Main projection | All 64 blocks reuse four INT8 activation rows per wave. |
| GDN | Two blocks split each V head. Convolution overlaps old-state replay. Both slices finish reading before the next stage overwrites history. Eight blocks normalize and gate the result. |
| QSA | Five blocks update queries and KV, one pools keys. Above 512 complete groups, 64 blocks score groups. Four blocks select and expand indices. One block per row and query head gathers FP8 KV. |
| Output and second HC | All blocks merge projection slices and inject the residual. The second HC overlaps row quantization with router logits on blocks 4–20. |
| Experts | Four blocks choose routes. 63 blocks process 36 gate/up routes. 36 blocks quantize intermediates. All 64 blocks reduce nine paths per row and inject the final residual. |

For diagnostics, profile the standalone layer check. An earlier service run
with online profiling failed during graph replay. The regular service path
was validated without online profiling.
