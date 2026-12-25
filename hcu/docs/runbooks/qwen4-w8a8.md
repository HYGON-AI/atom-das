# Qwen4-35B-A3B W8A8 on gfx936 and gfx938

Use one gfx936 or gfx938 card, BF16 activations, TP1 and no EP. This path
targets the compressed-tensors export with INT8 PLE and MTP. It expects
symmetric per-channel INT8 weights with FP32 scales, dynamic per-token
INT8 activations and stacked routed experts. The target output projections,
router, GDN B/A and HC projections remain BF16. The draft FC and attention
output projections have INT8 weights in the files even though the text
config excludes them. The loader checks both weights and scales, including
every slice of packed tensors.

Allow at least 20 GiB of locked host memory for the n-gram table plus
allocator overhead. The table stays pinned for the lifetime of the model.
A device-side gather reads INT8 rows using their HIP device address and
applies FP32 row scales in HBM. No host synchronization is needed in graph
replay. This deployment is for static weights and text completions.

## Start the server

Run from the repository root in a DTK 26.10 container. With W8A8 enabled,
`serve.sh` adds a private startup hook for the server and spawned workers.
A shared Python environment needs no system-wide hook. Set
`MODEL` to the mounted checkpoint, `VIEW` to a new directory, and `CARD`
to the physical card. Both paths should be absolute. This uses the bundled
fast tokenizer with the original config, index and weight files.

```bash
mkdir "${VIEW:?}"
ln -s "${MODEL:?}"/{config.json,generation_config.json,model*.safetensors*,tokenizer-compat/*} "$VIEW/"
export HIP_VISIBLE_DEVICES="${CARD:?}"
export ATOM_HCU_QWEN4_W8A8=1 ATOM_LOADER_NUM_THREADS=4
export ATOM_QSA_DRAFT_KV_BF16=1
export HIP_GRAPH_ACCUMULATE_DISPATCH=1 ACCUMULATE_DISPATCH_PROFILE_LEVEL=FULL_PROFILE
bash hcu/scripts/serve.sh --model "$VIEW" --served-model-name qwen4-35b-a3b \
  --kv_cache_dtype fp8 --index_cache_dtype bf16 \
  --tensor-parallel-size 1 --level 0 --cudagraph-mode FULL \
  --cudagraph-capture-sizes '[1]' --method mtp --num-speculative-tokens 3 \
  --max-model-len 8192 --max-num-batched-tokens 512 --max-num-seqs 1 \
  --gpu-memory-utilization 0.39 --host 127.0.0.1 --port 19346 --server-port 19346
```

This gfx938 command uses 39% of a 144 GiB card (about 56 GiB). The main
QSA K/V cache uses FP8. The index and draft caches stay BF16. On a 64 GiB
gfx936, a fraction of 0.82 gives a similar absolute budget. The gfx938
segments below have only been tested on gfx938.

Only enable the adapter for this export. The generic ATOM quantization
parser reads `quantization_config`, while this checkpoint supplies
`compression_config`. Other deployments should leave the switch unset.

## Optional decode optimizations

Choose these options independently before starting the server. All default to off.

- `ATOM_HCU_QWEN4_HC4=1` extends the target's two-kernel HC implementation
  through four rows, including the MTP3 verification step. The draft uses
  its regular HC path.
- `ATOM_HCU_QWEN4_FLYDSL_QSA=1` needs an HCU FlyDSL package (tested
  with `0.5.4+hcu.53a25b68`). For the portable paged GQA kernel, two KV
  heads and selection widths of at least 512, use 64 splits at one row
  and 16 splits at four rows. A FlyDSL kernel merges unnormalized FP32
  partials with their base-2 maxima and denominators on the current
  stream. Remaining automatic selections use one split.
- `ATOM_HCU_QWEN4_MOE4=1` uses four launches after routing one or four
  rows. Quantize the input, compute selected gate and up projections with
  SiLU and multiplication, quantize the intermediate, and accumulate the
  weighted down projections across eight routed experts and the shared
  expert. It uses unshuffled INT8 weights and FP32 accumulation. Other
  row counts keep the AITER path.

These are separate stages. The gfx950 Qwen Mono deployment checks still
apply. Check `Qwen4 INT8 PLE`, `Qwen4 W8A8` and (when enabled)
`FlyDSL QSA reduce` in the server log. The MTP model shares the target
embedding and LM head. Missing packed projection or PLE slices are errors.

## Local AITER adapter

The tested standalone setup uses unmodified aiter-das `f946acd` Python
sources with the container's compiled extensions. The [SGLang setup](sglang-qwen4.md)
uses the image package directly. Both keep ATOM's additions under `hcu/`.
Avoid installing a global `.pth` hook on a shared host. The launchers use
their own `sitecustomize` for these processes and therefore take precedence
over any other `sitecustomize` in the image.

On gfx938, `ATOM_HCU_QWEN4_W8A8=1` selects native Qwen4 operators if present.
Otherwise ATOM loads its own MQA logits, FP8 QSA, GDN and INT8 expert kernels.
Set `ATOM_HCU_QWEN4_AITER_PREFILL=0` to disable the prefill path. Decode still
uses the separate MOE4 and FlyDSL options below. Existing shape and layout
checks select the original implementations for unsupported inputs.

The GEMM adapter binds only the ATOM linear, embedding head and Qwen4
hyperconnection modules. It provides `out=` and handles stale kernel names.
The [197-row table](../../adapter/aiter_adapter/tuned_gemm_bf16_gfx938.csv)
requires W8A8, gfx938, HIP 7.2.26365, exact contiguous BF16 shapes, no bias
or scales, and the default tuning file. hipBLASLt kernel names and the
loaded rocBLAS build are checked separately. A mismatch falls through to
the installed dispatcher for that entry. The direct rocBLAS route requires
eager inference outside capture. Use `AITER_GFX938_EAGER_PREFILL=0` to
disable that route or `AITER_GFX938_BF16_GEMM=0` to disable the entire
local table before starting the process.

The local W8A8 MoE implementation handles 3 and 5 through 4096 rows.
It uses 64 output columns and a reduction tile of 256 for 8, 12 and
16 MTP3 verification rows. For large prompts the sort and both expert
GEMMs use the same 32, 64 or 128 row tile. A native provider without
an advertised `MAX_MOE_ROWS` keeps its 512-row limit.

On the supported BF16 tuning build, the target and draft use one GEMM
for up to four rows against the raw `[248320, 2048]` vocabulary weight.
One or two rows are zero-padded to four to avoid repeated GEMV calls.
Only live logits reach the sampler. The GEMM accumulation order can
change BF16 rounding near ties. `AITER_GFX938_BF16_GEMM=0` disables
this choice along with the local table. Leave `ATOM_HCU_QWEN4_FLYDSL_HEAD`
unset to measure this route.

## gfx938 Mono64 and single-request segments

Set `ATOM_HCU_QWEN4_MONO64=1` for one cooperative kernel per target layer
during single-request MTP3 verification. The worker builds or loads the
FlyDSL kernels at startup. With this JIT path, independently enable
`ATOM_HCU_QWEN4_MONO64_BATCH=1` for two to four verification requests and
`ATOM_HCU_QWEN4_MONO64_DRAFT=1` for one to four MTP draft requests.
Measure each setting at the intended concurrency, especially with four
requests. See the [Mono64 guide](qwen4-mono64.md) for
requirements, cache settings and verification. Mono64 is off by default.

Keep the three decode options above enabled for the FP8 KV baseline.
Enable these switches before launching the server to try the segments.

```bash
export ATOM_HCU_QWEN4_HC4=1 ATOM_HCU_QWEN4_FLYDSL_QSA=1 ATOM_HCU_QWEN4_MOE4=1
export ATOM_HCU_QWEN4_SEGMENTS=1
# Optional vocabulary projection outside the decoder layers
export ATOM_HCU_QWEN4_FLYDSL_HEAD=1
```

The segment switch enables FlyDSL for one or four contiguous BF16 rows.
A wave shares one weight row across the input rows. Additional waves in
the same launch quantize the input to the GDN QKVZ or the experts.
The standard router still uses a separate top-k kernel. To minimize
launches, add `ATOM_HCU_QWEN4_FLYDSL_ROUTER=1` with segments and MOE4.
One workgroup then handles all 257 finite logits, routing and quantization
for a token. This reduces parallelism and can increase latency.

The QSA index path specializes the 8192-token decode graph with 2048
group scores, a 512-group budget and a tail of up to three tokens. The
first kernel normalizes and rotates index queries and stores raw keys
and positions. The second pools completed groups, normalizes and rotates
their keys and writes the BF16 index cache. Their launch boundary makes
all raw rows visible. A separate kernel orders nonnegative group scores,
breaks ties by smaller column id and expands the winners and tail.
Other widths and index formats keep the native selector.

The head switch independently accelerates local BF16 logits with 248320
vocabulary rows. Row sampling, output buffers and argmax keep their ATOM
contracts. The first draft step runs eagerly. Cache compiled functions by
device, pointer types and shape, and pass current pointers and stream on
each call. Check both graph and eager intervals when profiling.

## Check the kernels

On an idle card, with the adapter startup hook and the repository on the
Python path, run `python -m pytest -q hcu/matrix/test_qwen4_w8a8.py hcu/matrix/test_qwen4_segments.py`.
The FlyDSL check skips when the package is absent. Use the same greedy
requests before and after enabling the options. Include arithmetic, record
retrieval across prefill chunks and a prompt longer than the 2048-token
selection budget. Reduction order can affect BF16 rounding and greedy
outputs. Check decoded answers and draft acceptance alongside timings.
