# Qwen4 的三种运行路径

先选一行并记录有效配置。每行给出一个可复现的起点，不能互相继承验收结果。

| 目标 | 启动与模型 | 核对 |
|---|---|---|
| BF16 混批稳定性 | [独立 ATOM](startup.md)，gfx938、TP2、level 0、eager，无 EP、投机、离线或在线量化 | `ATOM_HCU_QWEN4_REQUEST_SHAPES=1`，默认关。检查日志 `per-request projections enabled for eager BF16 TP2` 与实际分段 |
| W8A8 独立服务 | [独立运行手册](../../../hcu/docs/runbooks/qwen4-w8a8.md)，指定 35B-A3B compressed-tensors 导出，gfx936/938、TP1、BF16 激活 | tokenizer-compat 视图。示例为主 KV FP8、index 和 draft BF16、MTP3、FULL 图 BS1。显存按卡调整，gfx938 专项单列 |
| W8A8 双插件 | [组合运行手册](../../../hcu/docs/runbooks/sglang-qwen4.md)，gfx938 TP1，原模型目录含 tokenizer 和 processor | SGLang 调度，BF16 KV，关闭 radix，单并发。EAGLE 3 步、topk 1、4 draft tokens 表达该配方。默认逐步快照 |

## BF16 TP2 混批

沿 [qwen4_batch.py](../../../hcu/adapter/atom_adapter/qwen4_batch.py) 的 `_record_lengths → _lengths → _linear / _hyper_connection / _patch_gdn` 查数据。

- 元数据取调度器本次实际新增行数，及时从复用的主机缓冲复制。prefill 要求有 QSA 元数据、各段正长且总和匹配。decode 只在每条一行且有效计数一致时建立分段。重用元数据不能带上旧长度。用错总 prompt 长度会在分块和前缀命中时出错。
- [投影](../../../hcu/adapter/atom_adapter/qwen4_projection.py) 的 GEMM 行数 M 会改变归约顺序。保持每请求 M。特定 1–4 行 BF16 skinny 路径连单请求也会命中，验证与原内核逐位一致。HC 同时检查 mixed、stream、raw、pending residual 和 gate，区分 1–2 行、小行与多条大行混合、交错小行。
- [GDN](../../../hcu/adapter/atom_adapter/qwen4_gdn.py) 在每条长度 64 处分开 WY 算法。小于 64 的请求在点积前缩放，长请求有 16 行对角子块。各自用全局序号索引同一缓冲，再按原顺序更新状态。核对初始、末态、中间状态、反序和跳写的 checkpoint 槽。QSA 与 routed experts 仍打包执行。
- [启动器复用](../../../hcu/adapter/atom_adapter/qwen4_launch.py) 限单次 forward，当前要求 Triton 3.7.0、HIP 7.2.26365，BoltOps 三处另查精确构建。改变 dtype、步长、指针对齐、grid、流和参数，退出或异常后检查缓存清理。换构建后重跑原算子对照。

## W8A8 权重与状态

[安装入口](../../../hcu/adapter/atom_adapter/qwen4_w8a8.py) 分开挂到主模型和 MTP 模块。[validate](../../../hcu/adapter/atom_adapter/w8a8.py) 检查 `compression_config`、具体模型尺寸、每通道对称 INT8 权重与动态每 token INT8 激活。仅看 `quantization_config` 会漏掉这个导出。文件里的 draft FC 和注意力输出投影也要核对。

- 按每个 packed 分片分别追踪 weight 和 FP32 scale。Q/Gate 从逐头交织转为 Gate 在前、Q 在后，两者同步排列。路由专家写前 256 个槽，共享专家写 256 号槽。交换到达顺序，验证 gate/up/down 与缺片拒绝。路由输出为 8 路加 1 路共享，检查 ID 和权重各自的写入区域。
- INT8 PLE 的 128 片主机表保持 pinned，设备取 HIP 地址和逐行 scale。检查锁页预算（运行手册建议至少 20 GiB 加分配器开销）、权重生命周期、越界 ID 和图回放。看到 `Qwen4 INT8 PLE` 和 `Qwen4 W8A8` 后再查实际读取结果。
- [W8A8 prefill](../../../hcu/adapter/atom_adapter/qwen4_prefill.py) 的 GDN 要求单条 prefill，无 decode、spec mask、checkpoint 或中间态请求。短于 64 行走原实现，融合 WY 另有上限和能力判断。不能把 BF16 混批的 WY 分组直接套到此处。

## 分派和关闭实验

在新解释器启动前设置。下表给独立路径的默认值，组合启动器会强制导出多项为 1，先读脚本再做实验。若需要测试被脚本覆盖的选项，显式复现启动环境并只改一个变量，保存实际命令。

| 选项 | 条件与观察点 |
|---|---|
| `ATOM_HCU_QWEN4_W8A8=1` | 默认关。为该导出选择加载器。关闭后同一量化 checkpoint 可能无法加载，性能对照应保持加载器开启 |
| `ATOM_HCU_QWEN4_AITER_PREFILL=0`、`ATOM_HCU_QWEN4_GDN_WY=0` | gfx938 W8A8 下默认尝试专用 prefill，后者只关其 WY 融合。检查 `vars(aiter)` 的原生入口或仓内实现和最终返回。允许的 shape 仍可能拒绝 |
| `ATOM_HCU_QWEN4_HC4=1`、`ATOM_HCU_QWEN4_MOE4=1` | 默认关，分别扩大目标 HC 行范围和启用 1/4 行专家解码。`Experts.forward` 在绑定 prefill 后尝试 3 行与 5–512 行，2 行保留通用路径。单独测 1、2、3、4、5、512、513 行 |
| `ATOM_HCU_QWEN4_FLYDSL_QSA=1` | 默认关。[QSA](../../../hcu/adapter/atom_adapter/qsa_split.py) 在 W8A8 下优先检查此选项，2 KV 头、宽度至少 512 时 1/4 行分别用 64/16 splits。未走此分支再看 `ATOM_QSA_KV_SPLITS` 和实际 reduce 能力。检查 FP32 部分和、底数为 2 的最大值与分母 |
| `ATOM_HCU_QWEN4_SEGMENTS=1`、`ATOM_HCU_QWEN4_FLYDSL_ROUTER=1`、`ATOM_HCU_QWEN4_FLYDSL_HEAD=1` | 默认关。[gfx938 分段](../../../hcu/adapter/atom_adapter/qwen4_segments.py) 检查连续性、对齐与 1/4 行。紧凑 router 还需 segments 和 decode experts。head 独立。按实际投影、量化、索引和归并逐段确认，不能据此声称整层 Mono 已启用 |
| `AITER_GFX938_BF16_GEMM=0`、`AITER_GFX938_EAGER_PREFILL=0` | [本地 GEMM](../../../hcu/adapter/aiter_adapter/tuned_gemm.py) 前者关整表，后者仅关 eager 直调。默认尝试，检查 W8A8、gfx938、HIP、默认表、连续 BF16、无 bias/scale、精确 M/N/K、hipBLASLt 内核名与已加载 rocBLAS 构建。失配保留原分派 |

## 双插件加载和状态归属

按[组合桥](../../../hcu/adapter/atom_adapter/sglang_qwen4.py)核对实际进程。`SGLANG_PLUGINS=hcu,atom_sglang` 给出允许名单，不能据此推断实际注册顺序。

1. `atom_sglang` 入口来自 [pyproject.toml](../../../pyproject.toml)，缺安装 metadata 时桥会创建临时条目。已有同名入口要核对来源。专用 sitecustomize 局部屏蔽 cutlass，避免与 FlyDSL 重复注册 MLIR 类型。
2. 看 `ModelRegistry.models` 的目标类来自 `atom.plugin.sglang.models.qwen4_exp`。模型包装类要复制原生 `weights_mapping`，仅有 `packed_modules_mapping` 仍可能丢失堆叠专家及 scale。核对 `Loaded ATOM Qwen4 W8A8` 与 `Using ATOM Qwen4 attention`，并检查直接构造后端的草稿。首次 Triton 编译报 constexpr 时检查辅助函数是否被前序包装改写。
3. SGLang 管池和调度，ATOM 写 packed 滑窗。`_dense_verify` 在临时区计算后只写回有效 batch 的每步 dense 窗口，原生滑窗原样转发。检查未用槽、live state 和不合法 stride。
4. `ATOM_ENABLE_REPLAYSSM=0` 是该启动器的快照默认值，MTP 仍可开启。实验性 ReplaySSM 要在双方注册后检查实际 `update_mamba_state_after_mtp_verify`、游标与接受长度。类标记可能残留。历史上修好提交包装后仍出现错答，不能据此替换默认方案。
