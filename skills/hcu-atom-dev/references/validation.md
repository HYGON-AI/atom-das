# 回归矩阵与交付记录

按影响范围选测，保留修复前的反例、修复后正例和未命中时的对照。以下命令在仓库根执行。设备用例需目标 DTK/HCU 环境与已分配的空闲卡。记录实际运行数、skip 原因和首条失败。分母为零、只导入或只收集都不能用于判断数值正确。

## 无设备可做的检查

```bash
git diff --check
ATOM_COMPAT_STRICT=1 python hcu/scripts/upstream.py
python -m unittest discover -s skills/hcu-atom-dev/scripts -v
```

最后一项检查离线模型识别，并用标准库创建临时 venv，运行真实的启动入口、临时 .pth 和替身 bootstrap，覆盖父子进程、来源失配和钩子混用。它不加载真实 AITER。实际环境另做[来源检查](startup.md)。对 pin 没有读取到 SHA 的情形单列。

## 为新模型建立验收用例

按目标选择适用项。先固定有明确判据的输入和参考，再选能覆盖同一行为的现有测试。当前仓没有覆盖时在 `hcu/matrix/` 新增有判别力的用例，避免让无关模型的测试结果代替本次验收。

| 验收范围 | 最小输入和判据 |
|---|---|
| 构造与加载 | 核对真实模型类、必需分片、加载后参数和第一个读取算子。错误格式或缺片应明确失败 |
| 基础数值 | 对比同权重的可信实现或独立算子参考。生成任务检查首步和携带缓存的下一步，再比较完整短答。非生成任务比较实际输出张量与任务指标 |
| 状态与批量 | 单条、换序合批、跨页或跨块、复用后换输入，按请求对齐结果。覆盖本模型的分派阈值与最后一块 |
| 模态与预处理 | 以同文本不同媒体或同媒体不同位置区分预处理与融合，检查实际特征和响应。只测文本时明确限定结论 |
| 并行与优化 | 对目标拓扑实跑，检查各 rank 的分片和通信。按需补变输入图回放、投机接受与拒绝、后端命中和回退 |
| 共享组件 | 在另一个使用同一组件的模型或真实调用路径上验证旁路，检查未启用时仍保持原行为 |

## 现有测试索引

表中名称相对 [hcu/matrix/](../../../hcu/matrix/)，省略 `test_` 与 `.py`。默认用 `python -m pytest -q -rs`，标为脚本的三项按后文直接运行。测试实现限定的架构、依赖与覆盖范围以当前文件为准。

| 改动 | 测试名 | 需要检查 |
|---|---|---|
| 共享 AITER 兼容与 GEMM 绑定 | `local_aiter`、`gfx938_gemm` | 原生单例、PCP 查询、FP8 通信参数、失配、out 视图和 capture。模拟通信另补真实 TP |
| BF16 MoE、共享专家 | `bf16_moe_layout`、`aiter_routing`、`aiter_selection`、脚本 `topk_softmax_adapter` | post-load 加实际读取、补零、共享专家、索引和权重、旧五参路径 |
| 采样与 MTP | `greedy_topk`、`aiter_selection` | 局部实现和实际 aiter 导出、并列最小 ID、int32 anchor、原缓冲与换输入 replay |
| QK、attention 与分页 KV | 脚本 `qk_rmsnorm_adapter`、`attention_adapter`，另跑 `aiter_paged_kv`、`aiter_qsa` | Q/K 写回、量化拒绝、同源派生两种布局、窗口边界、动态选择与归并 |
| TP2 BF16 混批 | `qwen4_batch` | 投影、延迟残差、重复调用、分段 GDN 与 checkpoint。脚本级输入不能证明真实合批 |
| W8A8、PLE、FP4、MLA 写入 | `qwen4_w8a8`、`aiter_quantized` | 权重和 scale 同步交换、专家互不覆盖、主机表、INT8 解码、普通 MLA 写入。完整 MLA 另验 |
| MQA、GDN、prefill | `aiter_index_gdn`、`aiter_prefill` | 选择阈值、reset、状态和写入前拒绝。专家尾块另需实际分派对照 |
| gfx938 FlyDSL | `qwen4_segments`、`qwen4_w8a8` | router、索引尾部、分页更新、变输入回放，确认 FlyDSL 未被跳过 |
| SGLang 组合 | `sglang_qwen4`、`qwen4_w8a8` | 按[双插件测试命令](../../../hcu/docs/runbooks/sglang-qwen4.md)另起环境，查权重、注册顺序、commit 和卷积窗口 |

独立 ATOM 示例。使用[启动检查](startup.md)的 REPO、ATOM_ROOT、HCU、PROBE，先按本次配置设置卡、模型开关和 JIT 目录。通用测试与模型专项测试分别启动。下例为采样与选择算子，按目标能力替换测试文件。

```bash
(
  set -e
  export PYTHONPATH="$HCU/scripts/standalone:$HCU:$ATOM_ROOT:$PROBE${PYTHONPATH:+:$PYTHONPATH}"
  python -m atom_hcu_probe standalone
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs \
    hcu/matrix/test_greedy_topk.py hcu/matrix/test_aiter_selection.py
)
```

以下三个文件仅有 main 入口，pytest 收集会漏掉。用 `-m` 执行以触发私有 startup。若另一包占用了 matrix 名称，先查实际模块路径。

```bash
(
  set -e
  export PYTHONPATH="$HCU/scripts/standalone:$HCU:$ATOM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
  python -m matrix.test_attention_adapter
  python -m matrix.test_qk_rmsnorm_adapter
  python -m matrix.test_topk_softmax_adapter
)
```

表中以具体模型或架构命名的用例可参考其断言方式，只有实际配置和调用路径匹配时才计入本次覆盖。

## 回到实际服务

- 使用原模型和用户配方。核对端口归属、服务名、真实模型类与完整响应。短确定性题对完整答案和结束原因判分。检索题改变目标位置，覆盖跨分块、超选择预算和重复请求。量化验收绑定实际权重、scale、输入量化及所用参考。
- 需要比较独立 ATOM 与 SGLang 文本时，两服务在本机、ATOM 服务名与分词器路径相同，并且 SGLang 支持 `/generate` 时可用下例。脚本按 prompt 加续写重分词推导 ATOM ID，边界可能合词。严格逐 token 对照另取真实输出 ID。
- 依[首次分歧定位](triage.md)区分固定前缀、自由生成、混批稳定性和任务评分。图需实际回放记录，投机需 draft、verify 与提交。TP 需要各 rank 的证据。性能按[热测口径](performance.md)单列。

```bash
ALIGN_MODEL="${MODEL_PATH:?}" ATOM_PORT="${ATOM_PORT:?}" SGLANG_PORT="${SGLANG_PORT:?}" \
  python hcu/matrix/test_atom_vs_sglang.py
```

## 记录模板

| 项目 | 保留内容 |
|---|---|
| 来源 | 仓库 SHA 与工作区差异，ATOM pin 或外部 SHA，解释器、镜像、AITER 源码与扩展、DTK、架构和卡映射，组合依赖 |
| 复现 | 命令与有效环境、模型修订、tokenizer、请求 ID 与输入、并发与长度、TP、KV、MTP、Graph、预热和实际命中 |
| 判据 | 参考实现、阈值依据、原版与候选、旁路、首个分歧、完整响应或张量误差、样本量 |
| 结论 | 按启动、算子、图、服务、精度、性能列通过、失败、跳过或未测及原因。附日志位置、清理范围和剩余风险 |
