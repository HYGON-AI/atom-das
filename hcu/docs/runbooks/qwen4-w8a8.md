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

Run from the repository root in a DTK 26.10 container with the HCU startup
hook installed as described in the [adapter guide](../../README.md). Set
`MODEL` to the mounted checkpoint, `VIEW` to a new directory, and `CARD`
to the physical card. Both paths should be absolute. This uses the bundled
fast tokenizer with the original config, index and weight files.

```bash
mkdir "${VIEW:?}"
ln -s "${MODEL:?}"/{config.json,generation_config.json,model*.safetensors*,tokenizer-compat/*} "$VIEW/"
export HIP_VISIBLE_DEVICES="${CARD:?}"
export ATOM_HCU_QWEN4_W8A8=1 ATOM_LOADER_NUM_THREADS=4
export HIP_GRAPH_ACCUMULATE_DISPATCH=1 ACCUMULATE_DISPATCH_PROFILE_LEVEL=FULL_PROFILE
bash hcu/scripts/serve.sh --model "$VIEW" --served-model-name qwen4-35b-a3b \
  --tensor-parallel-size 1 --level 0 --cudagraph-mode FULL \
  --cudagraph-capture-sizes '[1]' --method mtp --num-speculative-tokens 3 \
  --max-model-len 8192 --max-num-batched-tokens 512 --max-num-seqs 1 \
  --gpu-memory-utilization 0.82 --host 127.0.0.1 --port 19346 --server-port 19346
```

The command budgets 82% of a 64 GiB gfx936 card. On a 144 GiB gfx938
card, use `--gpu-memory-utilization 0.39` for a similar absolute budget
(about 56 GiB) with this single-request configuration.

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

## Check the kernels

On an idle card, with the adapter startup hook and the repository on the
Python path, run `python -m pytest -q hcu/matrix/test_qwen4_w8a8.py`.
The FlyDSL check skips when the package is absent. Use the same greedy
requests before and after enabling the options. Include arithmetic, record
retrieval across prefill chunks and a prompt longer than the 2048-token
selection budget. Reduction order can affect BF16 rounding and greedy
outputs. Check decoded answers and draft acceptance alongside timings.
