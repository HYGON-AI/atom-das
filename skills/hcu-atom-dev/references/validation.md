# 环境与回归检查

## 排除跑错代码的情况

在目标 HCU 容器、ATOM 使用的 Python 3.10+ 环境中，从仓库根目录执行。以下以仓内 ATOM 为例。验证外部树时把 `ATOM_ROOT` 指向外部 checkout，核对实际导入路径，留意当前目录中同名包的优先级。

```bash
git status --short --branch
git rev-parse HEAD
export ATOM_ROOT="$PWD"
export PYTHONPATH="$PWD/hcu:$ATOM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -V
ATOM_COMPAT_STRICT=1 python hcu/scripts/upstream.py
```

仓内比较 `UPSTREAM` 标记与脚本的 pin，外部树比较 Git commit。看到 `pin unverified` 时仍需核对来源。启动脚本允许检查失败后继续运行，服务起来不能证明基线匹配。

首次配置专用环境时运行 `hcu/scripts/install_hook.sh`。它会写入当前 Python 的 site-packages，影响该环境之后启动的每个解释器。已有环境先检查下方路径，避免覆盖其他 checkout 的钩子。切换后重启相关进程。仅在撤销自己安装的钩子时运行 `hcu/scripts/install_hook.sh --remove`。

```bash
python - <<'PY'
import sys
from importlib.util import find_spec
print(sys.executable)
print("startup hook", getattr(sys.modules.get("atom_hcu_boot"), "HCU", None))
for name in ("atom", "aiter", "bootstrap"):
    print(name, find_spec(name).origin)
import aiter
print(aiter.__atom_compat_added__)
PY
python hcu/scripts/import_probe.py --root "$ATOM_ROOT" --only model_ops.moe
```

核对 hook 指向本仓 `hcu/`，检查探测分母大于零。变更公共导入链时去掉 `--only` 并比较失败模块列表。`--baseline` 只改变输出格式。要取得无钩子对照，使用未安装钩子的隔离环境。探测进程会主动导入模块，验证真实启动顺序时另起进程。

## 按改动选测

下表中的脚本从仓库根目录用 `python hcu/matrix/<文件名>` 直接执行，沿用上面的环境。部分脚本只在主入口运行，单看 pytest 收集结果会漏测。

| 改动 | 现有脚本 | 评审时检查 |
|---|---|---|
| BF16 专家权重 | `test_bf16_moe_layout.py` | 真实 post-load 和 fused_moe 串联，对比独立参考 |
| greedy 采样 | `test_greedy_topk.py` | 每行独立索引、并列最小 ID、k=1 和 k=2 |
| MoE 路由 | `test_topk_softmax_adapter.py` | 分开核对专家 ID 和权重，避免与词表采样混淆 |
| 分页注意力 | `test_attention_adapter.py` | 从同一份数据派生两种缓存布局，避免读写两端共享错误偏移 |
| QK 归一化 | `test_qk_rmsnorm_adapter.py` | 对照 Q、K 两路结果，补测改动涉及的视图和写回 |

新增路径在 `hcu/matrix/` 补最小回归。让旧行为在同一输入下暴露错误，再检查修复和门控外的原行为。数值容差写明参考精度和依据。涉及 TP 通信时保留实际多 rank 测试。

## 服务对照

两端已在本机提供同一模型、分词器和匹配的服务名时，设置实际模型路径及端口后执行。

```bash
ALIGN_MODEL="${MODEL_PATH:?set MODEL_PATH}" ATOM_PORT=8000 SGLANG_PORT=8030 \
  python hcu/matrix/test_atom_vs_sglang.py
```

该脚本优先比较文本。它从 prompt 加生成文本重新分词推导 ATOM ID，边界合词会影响结果。报告逐 token 对齐率时另取服务真实 ID，标清数据来源。

建议随结果保存以下信息，便于复验。

- 版本与环境，包括 atom-das SHA 和 dirty、ATOM pin 或外部 SHA、aiter-das 实际路径与版本、镜像、DTK、架构、物理卡和可见卡映射。跨框架时补齐对照端版本。
- 请求与执行，包括模型修订、输入 ID、采样、并发、TP、权重和 KV dtype、eager 或 Graph、MTP 配置及实际命中证据。
- 结果与边界，包括命令、通过数与总数、首个分歧、日志位置、未测项。原始日志和模型留在工作目录，提交可复现的最小用例。
