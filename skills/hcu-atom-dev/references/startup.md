# 启动与来源核验

## 先分清入口

| 任务 | 启动顺序 | 容易误判的地方 |
|---|---|---|
| 独立 Qwen4 W8A8 | [serve.sh](../../../hcu/scripts/serve.sh) 在 `ATOM_HCU_QWEN4_W8A8=1` 时前置 [standalone](../../../hcu/scripts/standalone/sitecustomize.py)，执行 ATOM bootstrap | pin 检查在前置私有目录之前执行。启动脚本容许检查失败 |
| 普通 ATOM、BF16 TP2 | 默认的 `serve.sh` 只添加 hcu 和 ATOM 路径。用下方进程私有目录，或专用环境已有的 `.pth` | 单独设置 `ATOM_HCU_QWEN4_REQUEST_SHAPES=1` 不会安装 Hook |
| Qwen4 双插件 | [专用启动器](../../../hcu/scripts/serve_sglang_qwen4.sh) 前置 [sglang_qwen4](../../../hcu/scripts/sglang_qwen4/sitecustomize.py)，先 ATOM bootstrap，再装组合桥和 HCU adapter | 私有目录会遮住其他 sitecustomize。更早执行的全局 `.pth` 仍会生效 |

从实际容器内查路径。检查解释器、实际用户、可写 JIT 目录、可见设备映射、空闲显存与利用率。核对 AITER Python、头文件、编译扩展和实际加载的 BLAS 库。只看 pip 版本会漏掉源码路径覆盖和旧 `.so`。不同构建分开缓存，保留首次编译失败信息。只操作本次分配的设备和自己启动的服务。

## 不加载模型的检查

在目标环境新 shell 中执行。独立 ATOM 需要 Python 3.10+，双插件桥使用 `tomllib`，已验证配方为 Python 3.12。以下默认用仓内 ATOM。外部树先设置绝对 `ATOM_ROOT`，从不含同名包的目录运行 Python，避免当前目录遮蔽。

```bash
export REPO="$(pwd -P)"
export ATOM_ROOT="${ATOM_ROOT:-$REPO}"
export HCU="$REPO/hcu"
export PROBE="$REPO/skills/hcu-atom-dev/scripts"
python -V
git status --short --branch
git rev-parse HEAD
ATOM_COMPAT_STRICT=1 python "$HCU/scripts/upstream.py"
```

[upstream.py](../../../hcu/scripts/upstream.py) 对仓内读标记，对外部读 Git HEAD。只比较 pin 前 12 位，`pin unverified` 也能返回 0。按需核对完整 SHA 和本地差异。只为这条命令设置 strict，长期开启会同时禁用兼容 finder。

选择上表对应的一条路径。在隔离的子 shell 中设置变量，避免让后续客户端继承。下例为独立 BF16 TP2，W8A8 改用 `export ATOM_HCU_QWEN4_W8A8=1` 并取消 REQUEST_SHAPES。探针会执行真实启动钩子，可能初始化设备或触发 JIT。

```bash
(
  set -e
  export ATOM_HCU_QWEN4_REQUEST_SHAPES=1
  unset ATOM_HCU_QWEN4_W8A8
  export PYTHONPATH="$HCU/scripts/standalone:$HCU:$ATOM_ROOT:$PROBE${PYTHONPATH:+:$PYTHONPATH}"
  python -m atom_hcu_probe standalone
  python -m scripts.import_probe --root "$ATOM_ROOT" --only model_ops.moe
)
```

私有钩子识别 `python -m` 和 `multiprocessing.spawn`。直接执行脚本、`python -c` 或标准输入都可能跳过。上面显式前置 standalone 也能为普通 ATOM 提供进程级启动。需要启动 BF16 服务时，在同样的子 shell 内用以下命令替换两条探针。先设置模型绝对路径、两张已分配的卡和空闲端口，按容量调整显存预算。

```bash
HIP_VISIBLE_DEVICES="${CARDS:?}" bash "$HCU/scripts/serve.sh" \
  --model "${MODEL:?}" --tensor-parallel-size 2 --level 0 --enforce-eager \
  --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 4 \
  --gpu-memory-utilization 0.80 --host 127.0.0.1 --port "${PORT:?}" --server-port "$PORT"
```

双插件先按[组合运行手册](../../../hcu/docs/runbooks/sglang-qwen4.md)准备依赖、设备和 JIT 目录。以下复现启动器的环境，启动器更新时对照其实际导出值。

```bash
(
  export PYTHONPATH="$HCU/scripts/sglang_qwen4:$HCU:$ATOM_ROOT:$PROBE${PYTHONPATH:+:$PYTHONPATH}"
  export HCU_ADAPTER_HOST=sglang SGLANG_PLUGINS=hcu,atom_sglang
  export SGLANG_EXTERNAL_MODEL_PACKAGE=atom.plugin.sglang.models
  export ATOM_HCU_QWEN4_W8A8=1 ATOM_HCU_QWEN4_HC4=1 ATOM_HCU_QWEN4_MOE4=1
  export ATOM_HCU_QWEN4_SEGMENTS=1 ATOM_HCU_QWEN4_FLYDSL_HEAD=1
  export ATOM_HCU_QWEN4_FLYDSL_QSA=1 ATOM_QSA_DRAFT_KV_BF16=1 ATOM_ENABLE_REPLAYSSM=0
  python -m atom_hcu_probe sglang_qwen4
)
```

[父子进程探针](../scripts/atom_hcu_probe.py) 读取已有模块和 ATOM 解析位置，不补调 install。父进程通过后才启动一个 spawn 子进程。检查两条 JSON 中的来源、PID、`compat` 和 `errors`。私有模式拒绝已发现的 `atom_hcu_boot` 路径污染。可追加 `--aiter-file /实际路径/aiter/__init__.py` 固定期望来源，否则只要求父子一致。冷启动可调整 `--timeout` 秒数。探针不校验 pin、扩展 ABI 或服务实际使用的模型。真实 worker 仍要检查导入顺序、rank 和运行日志。

## 环境级钩子与导入扫描

只在专用环境确需所有解释器启用时使用 [install_hook.sh](../../../hcu/scripts/install_hook.sh)。先检查目标 site-packages 里的 `atom_hcu_boot.{pth,py}` 和归属。脚本会写入或覆盖这两个文件，指定目录要被解释器作为 site 目录处理。普通 PYTHONPATH 目录中的 .pth 不会自动执行。只在明确撤销自己安装的钩子时使用 `--remove` 并指定原目录。安装或撤销后换新进程检查。

```bash
PYTHONPATH="$HCU:$ATOM_ROOT:$PROBE${PYTHONPATH:+:$PYTHONPATH}" python -m atom_hcu_probe pth
```

变更导入链时，在上述独立环境内去掉 `--only`，执行 `python -m scripts.import_probe --root "$ATOM_ROOT" --baseline`。记录退出码、stdout 失败列表和 stderr 分母，拒绝 0/0。该工具主动导入模块，可能触发可选依赖。对比前后同一环境，`--baseline` 只切换输出格式。要比较无适配状态，另用不含私有路径和环境级钩子的进程。
