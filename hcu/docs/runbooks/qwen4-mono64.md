# Qwen4 W8A8 verification and MTP draft on gfx938

Mono64 runs one cooperative kernel per enabled decoder layer for
Qwen4-35B-A3B W8A8. One request contributes four rows, one anchor and three
MTP proposals. Each layer consumes and returns four BF16 residual streams
per row, stored as a contiguous `[rows, 8192]` tensor. GDN and QSA have separate
kernels. Both include the two hyper-connections (HC), attention, routing,
eight routed experts, the shared expert and both residual injections.

This is an opt-in path for standalone ATOM, TP1 without EP, on a 64-CU
gfx938 with wave64. Start with the checkpoint, tokenizer and pinned-memory
requirements in the [W8A8 runbook](qwen4-w8a8.md). Use FP8 KV with 16-token
pages, BF16 index and draft KV, and a 16-entry ReplaySSM history. The JIT
path accepts up to 16,384 pages (262,144 positions including generated
tokens). Prebuilt backends retain their 512-page limit for QSA. Wider
tables fall back to the existing attention path. PLE, state cursor commits, the final mixer, vocabulary projection,
draft input projections, prefill and sampling run outside the cooperative kernel.
Keep the nine-route down projection loop rolled. Full unrolling on some
clang-22 builds increases VGPR usage without changing CTA residency.

## Enable FlyDSL JIT

From the repository root, set `VIEW` to the model view and `CARD` to an
idle physical device. On an existing W8A8 deployment, the switch for single-request
target verification is `ATOM_HCU_QWEN4_MONO64=1`. No separate build step is required.

```bash
export ROCR_VISIBLE_DEVICES="${CARD:?select an idle gfx938}"
export ATOM_HCU_QWEN4_MONO64=1
```

Two independent opt-ins extend the JIT path. Both require the switch
above. Leave them unset to retain the original serving behavior.

| Additional variable | Effect |
|---|---|
| `ATOM_HCU_QWEN4_MONO64_BATCH=1` | Target verification at batch sizes 2, 3 and 4 |
| `ATOM_HCU_QWEN4_MONO64_DRAFT=1` | MTP decoder layer at batch sizes 1 through 4 |

The worker traces the enabled GDN, QSA and draft variants before graph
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
PYTHONPATH="$PWD/hcu:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  python hcu/matrix/check_qwen4_mono64.py "${VIEW:?}" --batch
```

The [layer check](../../matrix/check_qwen4_mono64.py) loads real weights and
uses seeded synthetic activations and caches. It compares against a PyTorch
reference and checks graph replay, negative slots, noncontiguous pages,
ReplaySSM updates and the QSA selection boundary. Timings reuse fixed
addresses. The reported expert IDs can differ from the reference near
routing ties. Check decoded answers and acceptance with representative
requests before drawing conclusions about accuracy or latency.

## Serve and verify dispatch

Keep the Mono64 switch set. This example enables all decoder variants
and keeps the segments available for fallback. The two additional
switches can be changed independently between service launches.

```bash
export ATOM_ROOT="$PWD" ATOM_LOADER_NUM_THREADS=4
export ATOM_HCU_QWEN4_MONO64_BATCH=1 ATOM_HCU_QWEN4_MONO64_DRAFT=1
export ATOM_HCU_QWEN4_W8A8=1 ATOM_HCU_QWEN4_HC4=1
export ATOM_HCU_QWEN4_SEGMENTS=1 ATOM_HCU_QWEN4_FLYDSL_QSA=1
export ATOM_HCU_QWEN4_MOE4=1 ATOM_QSA_DRAFT_KV_BF16=1
bash hcu/scripts/serve.sh --model "$VIEW" --served-model-name qwen4-35b-a3b \
  --tensor-parallel-size 1 --kv_cache_dtype fp8 --index_cache_dtype bf16 \
  --level 0 --cudagraph-mode FULL --cudagraph-capture-sizes '[1,2,3,4]' \
  --method mtp --num-speculative-tokens 3 --max-model-len 8192 \
  --max-num-batched-tokens 4096 --max-num-seqs 4 --gpu-memory-utilization 0.85 \
  --no-enable_prefix_caching --host 127.0.0.1 --port 19487 --server-port 19487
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

### Long contexts

For 65,536 or 131,072 input tokens followed by 1,024 output tokens, set
`--max-model-len 135168` and use the four-request settings below. This
leaves room for draft tokens. Check cache capacity separately before
raising the context or concurrency limit. The 262,144-position boundary
was tested with a single layer and synthetic history, not a full server.

A table wider than 512 pages selects the long-context path even for a
short prompt. Queries with at most 512 complete groups bypass ranking.
Each group has four tokens. For longer histories the 16 blocks assigned
to one query row partition the groups in stripes of 64. Each block sorts
up to 2,048 scores in LDS and keeps the best 512 while processing up to
1,536 more per pass. A discarded key has at least 512 better keys in its
own partition, so it cannot win globally. Equal scores favor the smaller
logical group ID, regardless of physical page order.

The 64 blocks write 512 keys each into 256 KiB of global workspace.
After a grid barrier, 16 blocks each merge four sorted lists. After the
next barrier four blocks finish the row merges and expand the selected
groups, appending any incomplete tail. Tile loops contain only block
barriers. All blocks cross the same grid barriers, including padded rows.

### Multiple requests

A batch of B requests uses one cooperative launch per decoder layer per
pass. The target and draft step zero each use B tiles of four rows. Later
draft steps use a single tile of B rows. The page table row count
distinguishes four requests with one row each from one request with four
rows. Inactive rows stay in scratch, have no valid slots and cannot update
the KV cache or write past the output.

| Pass | B=1 | B=2 | B=3 | B=4 | KV / output projection |
|---|---:|---:|---:|---:|---|
| Target verification | 4 | 8 | 12 | 16 | FP8 for QSA / BF16 |
| Draft step zero | 4 | 8 | 12 | 16 | BF16 / W8A8 |
| Draft steps one and two | 1 | 2 | 3 | 4 | BF16 / W8A8 |

Look for `Mono64 Draft layer` with the corresponding `batch` and `rows`
values. Step zero computes all rows. The caller selects the accepted row,
runs the final mixer and projects the vocabulary. Each subsequent
proposal needs a new decoder call. Prefill and unsupported layouts retain
their original path.

### Parallel target verification

The cooperative grid has 64 blocks of 1,024 threads with 64 KiB LDS per
block. For two to four requests, narrow stages assign successive blocks
to different requests. In a stage with W tasks per request, task j is
handled by physical block j modulo 64. The request is j modulo B and
the local block is the integer quotient of j by B.

HC down uses 11 blocks per request. Each loads one 64 KiB tile,
computes three eight-column panels and reuses LDS for partial sums
only after all waves finish reading the tile. The last panel masks
columns above 259. Four requests use 44 blocks in one turn.

GDN uses 8 blocks per request for convolution, 32 for replay, and 8
for normalization. Each replay block owns a whole head. A lane updates
two adjacent V columns with the original 16-lane reduction order. The
block loads all its K and gate history before overwriting it. Requests
with different history lengths can finish independently. The grid
synchronizes between stages, outside the task loops. Four requests
need two replay turns of 16 blocks per request. With three requests the
second turn has 32 tasks. The idle blocks still join the grid barrier.

QSA ranking and attention each make B turns. On turn k, physical block
b keeps its local work index b and advances to request
`(k + floor(b / 16)) mod B`. With four requests, each gets 16 blocks
per turn. With three, the extra 16 blocks rotate between requests.
Cache writes, pooling, ranking, merging and selection each finish across
the batch before their results are read. The draft retains its original
four-row schedule.

INT8 projections stage activation rows with 16 bytes of padding after
each row. Groups of four lanes load contiguous 64-byte weight fragments
and permute them within the wave for MMAC. This keeps the row-major
expert weights shared with prefill. The activation tile starts at byte
20,480, above the route table, and ends at byte 53,504 (exclusive).

The projection waves use all four MMAC accumulator slots for up to 16
tokens. After routing, each block builds an identical compact list of
active experts in LDS. The grid splits each expert's gate/up projection
over two blocks and its down projection over eight. All tokens sharing
an expert use the same weight panel. The down projection stores FP32
partials over the previous HC and attention buffers after their last
read. The final reduction preserves the eight routed experts' order and
adds the shared expert last.

Target weights are packed once and shared by both verification variants.
Scratch is global memory per tile (429,040 bytes for GDN and 798,752 for
JIT QSA or draft). Each GDN tile reads its own slot and accepted count.
The QSA variants advance the page table, slot mappings and mRoPE input
together. The standalone `--batch` check compares output and persistent
state against independent single-request calls and exercises graph replay.

For three and four requests, the GDN check also replays one graph with
identical and then different expert choices. It also reverses live slots,
pads one request and checks the output and state at replay history
lengths 8, 9 and 12. Benchmark both switches
separately. The weight reuse depends on how many distinct experts the
batch selects. Measure acceptance and latency for your traffic.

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
OBJ=$(mktemp -d)
for kind in gdn qsa; do
  ROCR_VISIBLE_DEVICES="" FLYDSL_GPU_ARCH=gfx938 \
    PYTHONPATH="$PWD/hcu:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
    python -m adapter.atom_adapter.qwen4_mono64.flydsl_layer "$OBJ" "$kind"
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

The workspace sizes below are per four-row tile. Batched target
verification uses one tile per request. Barrier counts apply to a
complete layer invocation.

| Backend | Layer | Grid barriers | Static LDS (B) | Workspace (B) |
|---|---|---:|---:|---:|
| FlyDSL JIT B2–4 | GDN | 17 | 65,536 | 429,040 |
| FlyDSL JIT B2–4 | QSA | 20 | 65,536 | 798,752 |
| FlyDSL B1 | GDN | 16 | 65,536 | 429,040 |
| FlyDSL JIT B1 | QSA | 18 or 19 with long ranking | 65,536 | 798,752 |
| FlyDSL prebuilt | QSA | 18 | 65,536 | 536,608 |
| HIP C++ | GDN | 19 | 32,864 | 429,040 |
| HIP C++ | QSA | 20 | 54,464 | 536,608 |

FlyDSL stages the four HC inputs in 64 KiB of LDS. It packs static BF16
weights before graph capture and retains raw weights for prefill and
fallback. Budget an additional 1.33 GiB across 40 layers. Each kernel
instance belongs to one layer. Recreate the runtime and recapture after
any weight update, including in-place updates.

| FlyDSL stage | Single-request blocks and dependencies |
|---|---|
| HC | 16 blocks normalize row/stream pairs. Then 33 run the down projection and 32 run the up projection. |
| First quantization | Blocks 0–3 quantize rows. Blocks 4–7 run GDN BA or 4–43 run the QSA index projection from the same BF16 input. |
| Main projection | All 64 blocks reuse four INT8 activation rows per wave. |
| GDN | Two blocks split each V head. Convolution overlaps old-state replay. Both slices finish reading before the next stage overwrites history. Eight blocks normalize and gate the result. |
| QSA | Five blocks update queries and KV, one pools keys. Above 512 complete groups, 64 blocks score groups. For wide tables, 16 blocks merge candidates. Four blocks select and expand indices. One block per row and query head gathers FP8 KV. |
| Output and second HC | All blocks merge projection slices and inject the residual. The second HC overlaps row quantization with router logits on blocks 4–20. |
| Experts | Four blocks choose routes. 63 blocks process 36 gate/up routes. 36 blocks quantize intermediates. All 64 blocks reduce nine paths per row and inject the final residual. |

For diagnostics, separate profiling from timed requests. On DTK 26.10
enabling HIP tracing during cooperative graph replay can crash in
`hipGraphLaunch`. Use a separate server with `--enforce-eager --cudagraph-mode NONE`
to inspect the layer kernels. Eager timings include host dispatch costs.
