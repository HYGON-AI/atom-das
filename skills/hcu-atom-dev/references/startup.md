# 启动与来源核验

## 确定启动范围

| 本次使用的入口 | 检查方法 |
|---|---|
| 独立 ATOM 语言模型服务 | [serve.sh](../../../hcu/scripts/serve.sh) 一般只添加 hcu 和 ATOM 路径。普通模型在当前进程显式前置 [standalone](../../../hcu/scripts/standalone/sitecustomize.py)，示例见下。不要为触发启动钩子打开其他模型的量化开关 |
| 已配置环境级钩子的专用环境 | 用下方 `pth` 检查。避免与私有启动目录叠加 |
| 框架插件、专用启动器或其他任务 | 先核对实际入口、启动次序、注册表和宿主 worker。按相应[运行手册](../../../hcu/docs/runbooks/)检查目标架构是否适用。已有启动器可能固定模型、后端或覆盖参数，不能直接套用 |

先查实际用户、解释器、可写 JIT 目录、设备可见性、空闲显存与利用率。记录 AITER Python、头文件、加载扩展、DTK 与 BLAS 来源，防止源码路径覆盖或复用旧构建。只用本次分配的资源。

## 在根目录核对版本

在目标环境的干净 shell 中运行。使用 ATOM 所需的 Python 3.10+，具体依赖以实际目标为准。外部 ATOM 源码先设置绝对 `ATOM_ROOT`，记下以下路径后切到不含同名包的目录执行探针和服务。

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

[upstream.py](../../../hcu/scripts/upstream.py) 对仓内读标记，对外部读 Git HEAD。只比较 pin 前 12 位，`pin unverified` 也能返回 0。核对完整 SHA 和本地差异。只为这条命令设置 strict，长期开启会同时禁用兼容 finder。

## 验证父子进程和目标模块

把 `MODULE` 设为[模型适配流程](model-adaptation.md)得到的 Python 模块全名。先确认没有继承其他模型的专用开关、旧适配目录或环境级钩子。私有钩子匹配 `python -m` 和 `multiprocessing.spawn`，直接运行脚本、`python -c` 或标准输入可能跳过。探针可能初始化设备或触发 JIT。

```bash
(
  set -e
  export PYTHONPATH="$HCU/scripts/standalone:$HCU:$ATOM_ROOT:$PROBE${PYTHONPATH:+:$PYTHONPATH}"
  python -m atom_hcu_probe standalone
  python -m scripts.import_probe --root "$ATOM_ROOT" --only "${MODULE:?}"
)
```

[父子进程探针](../scripts/atom_hcu_probe.py) 不会手动补装 Hook。父进程通过后启动一个 spawn 子进程。查看两条 JSON 的 PID、模块来源、`compat` 和 `errors`。可用 `--aiter-file` 指定期望的 aiter/__init__.py，否则仅检查父子来源一致。冷启动可调 `--timeout` 秒数。真实 worker 的模型类、设备、扩展 ABI 和最终执行分支仍需另查。

[导入扫描](../../../hcu/scripts/import_probe.py) 的 `--only` 是子串匹配，检查匹配范围及非零分母。改公共导入链时去掉 `--only` 及其值，加 `--baseline`，记录退出码、stdout 失败列表和 stderr 分母。该选项只切换输出格式。扫描会主动导入模块，验证真实启动时另起进程。

## 独立服务示例

选择实际分配的可见卡和空闲 `PORT`，设置 `MODEL` 为绝对模型路径，`TP` 为目标并行度。先确认当前 [OpenAI 入口](../../../atom/entrypoints/openai_server.py)支持该模型。以下是支持 eager 的模型用于定位的起点，按需补齐模型要求的参数。保留目标量化和拓扑。若目标要求图模式，另用原始配置验收。

```bash
(
  set -e
  export PYTHONPATH="$HCU/scripts/standalone:$HCU:$ATOM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
  bash "$HCU/scripts/serve.sh" --model "${MODEL:?}" --tensor-parallel-size "${TP:?}" \
    --level 0 --enforce-eager --host 127.0.0.1 --port "${PORT:?}" --server-port "$PORT"
)
```

确认服务进程和端口归属、模型名称、每个 rank 的设备、加载与警告，再发目标请求并保存原始输出。只清理自己启动的服务。

## 环境级钩子

只在专用环境确需所有解释器启用时使用 [install_hook.sh](../../../hcu/scripts/install_hook.sh)。先检查目标 site-packages 中 `atom_hcu_boot.{pth,py}` 的归属。脚本会写入或覆盖它们。普通 PYTHONPATH 目录中的 .pth 不会自动执行。仅撤销自己安装的钩子时使用 `--remove` 并指定原目录。变更后换进程核验。

```bash
PYTHONPATH="$HCU:$ATOM_ROOT:$PROBE${PYTHONPATH:+:$PYTHONPATH}" python -m atom_hcu_probe pth
```
