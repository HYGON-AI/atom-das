# 从一个 checkpoint 开始适配

先用一句话写清目标，例如“用指定导出在分配的卡上完成多轮文本生成，保留原量化和 TP，要求支持变长混批”。从用户请求、文件和日志获取已有信息。仅在缺失信息会改变实现或验收时再补问。未指定型号、卡数、量化或后端时，先做静态盘点，别沿用上一模型的值。

## 1. 找到实际实现

确定入口是独立 ATOM、外部框架加载 ATOM，还是其他任务。独立语言模型沿 [配置解析](../../../atom/config.py) 的 `get_hf_config`、[模型注册表](../../../atom/models/registry.py) 的 `support_model_arch_dict` 和 [get_model](../../../atom/model_engine/model_setup.py) 追踪。它用解析后的 `hf_config.architectures[0]` 找类，目录名、`model_type` 和类名可能不同。

本地有 Hugging Face 格式的配置时设置 `MODEL` 为 checkpoint 目录。[离线检查工具](../scripts/inspect_model.py)只读 JSON 和源码字面量，不导入模型或运行 checkpoint 代码。默认使用仓内源码，可用 `ATOM_ROOT` 或 `--atom-root` 指定外部树。

```bash
python -I -S skills/hcu-atom-dev/scripts/inspect_model.py "${MODEL:?}"
```

退出码 0 表示找到静态候选，1 表示未匹配，2 表示输入、配置或注册表解析失败。核对输出中的根配置、子配置和量化元数据。将 `module` 的值设为 `MODULE`，用于[定向导入检查](startup.md)。真实运行时还要核对规范化配置、实例类型、源码路径和实际后端。若源码版本使用动态注册，直接检查运行时注册结果。

- **已登记且有对应功能**。先跑最小请求。若 HCU 特有的导入、算子或布局失败，沿[实现归属](development.md)补差异。已有路径可用时保留它。
- **已登记但只支持部分能力**。核对具体方法和加载时跳过的权重。例如 [Mistral3TextOnly](../../../atom/models/mistral3.py) 跳过视觉塔和投影。若目标需要图像输入，列出缺少的处理器、编码器和融合步骤，不能用文本结果代替。
- **没有匹配类**。先查别名、复合配置、实际宿主及上游目标版本。已有等价类时逐项核对层结构、位置编码、权重与缓存语义，再决定是否复用。确实缺少模型实现时，单列模型实现与注册工作，明确配置解析、构造、加载、前向、输出及测试。不要改 checkpoint 架构名骗过分派，也不要把缺整层误诊为 AITER 缺符号。
- **其他入口**。多模态另查[处理器注册](../../../atom/multimodal/registry.py)和[引擎衔接](../../../atom/model_engine/multimodal_runtime.py)。插件按[宿主准备逻辑](../../../atom/plugin/prepare.py)检查实际注册与包装类。扩散模型按 [pipeline 注册表](../../../atom/diffusion/registry.py) 核对 `model_index.json` 的 `_class_name` 和显式 pipeline 设置，按阶段验证输入、潜变量和输出。

## 2. 画出一条真实的数据路径

只选目标模型涉及的行。每处记录输入由谁产生、运行时实际调用、输出由谁读取、最小反例和参考值。对存在多种层的模型，每种层至少选一个代表，分别检查 prefill 与 decode。

| 能力 | 源码起点 | 要验证的差异 |
|---|---|---|
| 配置与构造 | [模型初始化](../../../atom/model_engine/model_setup.py)、[ModelRunner](../../../atom/model_engine/model_runner.py) | 真实设备与 rank、层分布、有效 dtype、量化排除项。`get_model` 在构造前按模型类映射重写量化层名，实例创建后再补映射可能太晚 |
| 输入和输出 | [请求入口](../../../atom/entrypoints/)、[词嵌入和输出头](../../../atom/model_ops/embed_head.py)、[采样](../../../atom/model_ops/sampler.py) | chat 模板、特殊 ID、分词边界、词表分片、共享权重、logits 行选择和结束条件 |
| Dense 与注意力 | [linear](../../../atom/model_ops/linear.py)、[Attention 工厂](../../../atom/model_ops/base_attention.py)、[分页实现](../../../atom/model_ops/paged_attention.py) | Q/K/V 拆分、头数与复制、RoPE 位置、掩码、缓存页和窗口。MLA、稀疏或混合注意力另追实际实现，不强制改成普通 GQA |
| MoE | [路由](../../../atom/model_ops/topK.py)、[专家计算](../../../atom/model_ops/moe.py) | 选择和归一化、共享专家、分片和归约。例如 [MixtralMoE](../../../atom/models/mixtral.py) 构造 FusedMoE 时指定 `reduce_results=True`，检查实际归约，避免外层重复执行 |
| 线性注意力或其他状态层 | [状态管理](../../../atom/model_engine/state_runtime.py)、[状态池](../../../atom/model_engine/state_pool.py) | 初态、每步更新、分块边界、前缀命中、请求取消后槽位复用。按本次调度的有效长度校验 |
| 投机、编译与融合 | [草稿工厂](../../../atom/spec_decode/factory.py)、[模型注册表](../../../atom/models/registry.py)、[ModelRunner](../../../atom/model_engine/model_runner.py) | 主干和草稿分别核对，检查安装时机、变输入回放、接受与回滚。仅命中局部优化时记录实际范围 |
| 多模态与分布式 | [输入处理](../../../atom/multimodal/processing.py)、[并行组件](../../../atom/distributed/) | 媒体占位展开后的区间与特征行对齐，各 stage 持有的层与中间张量、rank 间传递和最终输出 |

## 3. 追一组权重到第一次使用

从 checkpoint 索引找到真实的 tensor 名和分片。沿 [loading_core](../../../atom/model_loader/loading_core.py)、[名称改写](../../../atom/model_loader/weight_names.py)、[分派](../../../atom/model_loader/weight_dispatch.py) 和 [后处理](../../../atom/model_loader/loader.py) 追到算子。按实际 loader 核对以下内容。

1. 分别列源名称和 dtype、目标参数与切片、TP/EP 分片轴、加载后的 shape 和 stride。对 QKV、gate/up、专家等打包权重逐片检查缺失、重复与乱序到达。区分合法共享、跳过与漏载。
2. 对量化层核对存储格式、激活量化时机、scale 粒度和方向、零点、分组及对齐。重排权重时同步验证 scale 和索引。区分预量化与在线量化，检查未量化层的旁路。
3. 查 padding、shuffle、预处理权重和实际 kernel 读法。宿主可能接管部分 post-load。校验每一步只执行一次，拿真实 post-load 产物与独立计算比较。dummy 权重只能验证执行路径。

## 4. 逐项扩大验证

先走实际支持的最小配置。生成模型用固定合法输入验证首步 logits、第二步缓存读取和短续写。再按目标加入长短混批、真实并行、图回放、投机或媒体输入。必须量化或多卡才能运行的模型保留这些条件。首轮失败按[首次分歧定位](triage.md)缩小范围。

为本轮交付写一行或多行 `模型修订 | 入口和模态 | 卡型与并行 | 权重和缓存格式 | 运行模式 | 验收请求和参考 | 结果与限制`。将[回归矩阵](validation.md)中尚无覆盖的能力补成最小测试。
