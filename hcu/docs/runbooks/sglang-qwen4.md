# Qwen4 W8A8 with the HCU and ATOM SGLang plugins

Use [serve_sglang_qwen4.sh](../../scripts/serve_sglang_qwen4.sh) from this
checkout for the Qwen4-35B-A3B W8A8 compressed-tensors PLE MTP export.
The tested scope is text generation on one gfx938, TP1, one running request,
BF16 KV and no radix cache. Use the original model directory with its Qwen4
tokenizer and processor. The tokenizer-only view in the
[standalone runbook](qwen4-w8a8.md) lacks the processor SGLang needs.

The tested stack includes SGLang 0.5.22, hcu-adapter g69cd04,
hcu-sglang-plugin g92ca9a, HCU FlyDSL 0.5.4, Python 3.12 and DTK 26.10.
The launcher needs both HCU packages and does not require a global ATOM
installation. Allow at least 20 GiB of locked host memory for INT8 PLE.
For the tested AITER source setup, point `AITER_ROOT` at a compatible
aiter-das checkout. Use the image's matching prebuilt extensions.

## Launch

Run in the container from the atom-das root. Set `MODEL` to the checkpoint,
`CARD` to an idle device and `AITER_ROOT` to the aiter-das tree.

```bash
export HIP_VISIBLE_DEVICES="${CARD:?}" OMP_NUM_THREADS=4
export PYTHONPATH="${AITER_ROOT:?}${PYTHONPATH:+:$PYTHONPATH}"
export MOE_C_DIR="$AITER_ROOT/3rdparty/moe_c"
export AITER_JIT_DIR="$(mktemp -d)"
ln -s /usr/local/lib/python3.12/site-packages/aiter/jit/*.so "$AITER_JIT_DIR/"
export SGLANG_WARMUP_TIMEOUT=1200
args=(
  --model-path "${MODEL:?}" --served-model-name qwen4-35b-a3b
  --trust-remote-code --host 127.0.0.1 --port 30000
  --tp-size 1 --dtype bfloat16 --context-length 8192
  --mem-fraction-static 0.72 --chunked-prefill-size 512 --page-size 64
  --max-running-requests 1 --disable-radix-cache --kv-cache-dtype auto
  --attention-backend aiter --moe-runner-backend aiter --watchdog-timeout 1200
)
mtp=(
  --speculative-algorithm EAGLE --speculative-num-steps 3
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
  --speculative-moe-runner-backend aiter
)
hcu/scripts/serve_sglang_qwen4.sh "${args[@]}" "${mtp[@]}" \
  --cuda-graph-max-bs-decode 1 --cuda-graph-bs-decode 1
```

Omit `"${mtp[@]}"` for regular decoding. For eager execution replace the
two graph arguments with `--disable-cuda-graph`. Allow time for cold JIT.
Look for both `Loaded ATOM Qwen4 W8A8` and `Using ATOM Qwen4 attention`
in the scheduler log. Confirm actual generation as well as HTTP readiness.

```bash
curl -fsS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"请只用数字回答，17加23是多少？"}],"temperature":0,"max_tokens":48,"chat_template_kwargs":{"enable_thinking":false}}'
```

## Integration boundaries

The launcher adds a private startup directory to PYTHONPATH. It starts the
ATOM compatibility layer before hcu-adapter in the server and spawn workers,
and blocks the optional Cutlass import there to avoid competing MLIR type
registrations with FlyDSL. It exposes the entry point from pyproject.toml
through temporary metadata if the package is not installed. Keep this
startup directory out of global PYTHONPATH. This is a Qwen4-only launcher.

SGLang owns scheduling and memory pools. The HCU plugin handles the released
model configuration and dense convolution windows. ATOM loads the native
weights and supplies attention for both the main model and the NextN draft.
The GDN bridge writes a packed history into scratch space and copies each
step back to the dense pool. Native sliding-window views pass through.

The default `ATOM_ENABLE_REPLAYSSM=0` keeps MTP enabled with per-step
snapshots. The experimental `ATOM_ENABLE_REPLAYSSM=1` path checks the
actual commit method after both plugins have registered. An HCU method
replacement can leave ATOM's class flag set while bypassing the ring
cursor update. The adapter reinstalls the ATOM wrapper around the
current platform implementation before graph capture. Plugin allowlist
order alone does not establish registration order. ReplaySSM can still
produce different answers from snapshots, including an incorrect answer
in the small GSM8K check. Keep snapshots for the validated configuration.

## Tests

Use the same AITER environment on an idle card, without a running server.

```bash
export ATOM_ROOT="$PWD" HCU_ADAPTER_HOST=sglang
export SGLANG_PLUGINS=hcu,atom_sglang
export SGLANG_EXTERNAL_MODEL_PACKAGE=atom.plugin.sglang.models
export ATOM_HCU_QWEN4_W8A8=1 ATOM_ENABLE_REPLAYSSM=0
PYTHONPATH="$PWD/hcu/scripts/sglang_qwen4:$PWD/hcu:$PWD:$PYTHONPATH" \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
  hcu/matrix/test_sglang_qwen4.py hcu/matrix/test_qwen4_w8a8.py
```
