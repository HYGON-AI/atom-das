# 从 ATOM 调用点选择改动位置

先找到用户路径下实际的 `from ... import ...`、调用参数和消费结果的下一步。用一个失败例说明要补的行为，例如共享专家会增加权重列，普通五参数调用仍应保持原行为。写下 dtype、shape、stride、有效行、量化尺度、原地写入、返回对象身份和副作用。跨 rank 时加上分片维度与负责归约的一层。

## 由谁负责

| 缺口 | 仓内入口 | 反例和边界 |
|---|---|---|
| 缺顶层名、子模块、模块内属性 | [兼容注册表](../../../hcu/compat/aiter/atom_compat/__init__.py) 的 `REGISTRY`、`SUBMODULES`、`MODULE_ATTRS` | 分别用真实的 import 写法复现，检查父包属性和定义模块。原生模块存在但尚未导入时也要测 |
| 同一运算的签名变了 | [signature_compat.py](../../../hcu/compat/aiter/atom_compat/signature_compat.py) | 旧 RMSNorm 只可丢弃 `use_model_sensitive_rmsnorm=0`。非零应拒绝。all-reduce 的 `ca_fp8_quant` 可能要转交 `open_fp8_quant`，覆盖位置参数、显式值和冲突 |
| 参数改变了数学或数据布局 | [aiter_adapter](../../../hcu/adapter/aiter_adapter/) 实现计算，compat 处理选择 | [扩展 topk](../../../hcu/compat/aiter/atom_compat/topk_adapter.py) 先保存原函数，再更新包与仍指向它的定义模块。测试普通调用、共享专家、有效行及拒绝条件 |
| ATOM 专用加载、元数据、局部算子或调优 | [atom_adapter](../../../hcu/adapter/atom_adapter/) 与 [posthoc](../../../hcu/adapter/atom_adapter/posthoc.py) | 尽量在已有构造或消费点选择后端。局部 GEMM 只给相关 ATOM 模块绑定，不改外部单例 |
| 模型构造前需要使用现有公开注册接口 | [ATOM 扩展机制](../../../atom/extensions.py) | 独立 ModelRunner 初始化时加载。先确认该阶段来得及，模块顶层已绑定的名称无法靠后续注册修复。检查编译缓存因素和预加载限制 |
| 外部框架接管模型、权重或状态 | [宿主入口](../../../atom/plugin/)、[Attention 工厂](../../../atom/model_ops/base_attention.py) | 查看宿主实际构造的类型和调用顺序。将适配限定在对应宿主，检查独立运行路径不受影响 |
| 需要改变 ATOM 源文件 | 先查已有扩展点与上述入口，再看 [patches 约定](../../../hcu/patches/README.md) | 确实不能外置才用独立 patch，说明原因、基线和退出条件。不要在运行时改写源码、镜像包或 DTK 头文件 |

通用能力若适合交回 AITER，单列对外 ABI、原生实现与回退的条件和跨消费者测试。当前仓库应能说明使用发行版 AITER 时的行为。移植来源、版权和许可按[第三方清单](../../../THIRD_PARTY_NOTICES.md)处理，已有文件的原声明保留。

## 新接入一条路径

1. **验证能力。** 先查原生签名、返回约定与实际设备支持。看 [bootstrap](../../../hcu/bootstrap.py) 的逐项判断。`SUBMODULES` 只对部分名字额外检查 `find_spec`，不能假定磁盘上有文件就会自动让位。可选能力用 `vars(module).get(name)` 排除动态占位，再测实际语义。不要伪造 gfx 或整体替换 `sys.modules["aiter"]`。
2. **区分缺失与拒绝。** [finder](../../../hcu/compat/aiter/atom_compat/finder.py) 位于真实查找器之后，能为缺失子模块合成调用时报错的函数。ATOM 若已有 `except ImportError` 路径，应保留它，例如 `fast_launch` 的 BYPASS。探测函数需要返回准确的支持状态。无法等价计算时给出具名异常，禁止用空结果或全零填充冒充成功。
3. **控制作用域。** 从 `bootstrap.install()` 注册 `posthoc.install(模块全名, hook)`。在模块执行结束后保存当时有效的函数，未命中直接调用它，保留前序合法包装及异常。检查重复安装和先导入情况，既有模块不会自动重跑。常规安装由 `_DONE` 保护，强制安装不能用来模拟干净进程。
4. **在副作用之前决定。** 先检查 shape、stride、dtype、设备、量化、并行、输出缓冲和状态槽。拒绝时证明未写入。已更新卷积状态、KV 或通信后不能捕获任意异常再走一遍原函数。例如带卷积缓存的层要在卷积更新之前验证后续计算能否接收该状态。
5. **证明实际使用。** `aiter.__atom_compat_added__` 记录首次注入与 armed。`posthoc.applied` 只收集返回说明的 Hook，有些成功路径无记录。再检查消费者持有的对象、实参、分支计数或实际 kernel。主进程、worker、预先绑定别名、spawn 后首次导入分别核对。重复调用 install 返回的简表可能少于首次摘要。

## 容易被名称掩盖的差异

- [FP8 dtype](../../../hcu/compat/aiter/atom_compat/dtype_override.py) 处理导入期 `torch.finfo` 对非浮点类型的拒绝。`ATOM_COMPAT_NO_DTYPE_OVERRIDE=1` 可做原生对照。名称能解析不代表设备支持某条 FP8 计算路径。
- [KV 写入](../../../hcu/compat/aiter/atom_compat/cache_root.py) 只在未量化路径将缺失的 scale 转为单位值。FP8 缺 scale 仍应拒绝。验证必须读回相同的物理槽，不能只比较传给算子的参数。
- 旧兼容层有的开关按非空字符串判定，例如 `ATOM_COMPAT_STRICT`。要关闭这类开关使用 `unset`，写 `0` 仍会生效。另一些开关会与字符串 `1` 比较，先看读取处。

## 在外部框架中使用 ATOM

1. 确定谁解析配置、构造模型、拥有内存池和执行采样。检查宿主实际加载的类、插件入口和后端。允许名单不保证注册顺序，也不能证明最终方法仍然指向预期实现。`ATOM_EXTENSIONS` 的加载范围仅限独立的 ModelRunner。
2. 主模型和可选草稿可能从不同入口构造。分别追踪权重映射、量化后处理、attention backend 和状态提交。包装类复制了 packed 映射仍可能遗漏普通名称映射。
3. 若宿主使用独立状态窗口，算子要求重叠视图，先验证尺寸和步长。必要时用临时区转换，只写回有效槽，断言未使用槽与当前请求的已提交状态不受影响。测不同注册顺序和关闭功能后的实际方法。

## 写回归时

- 先做一个最小有判别力的失败输入。数学用独立实现，保留会被覆盖的输入副本，整数、索引、槽位、别名分别断言。浮点记录误差和阈值依据。验证 padding、空行、非连续视图、`out=` 的身份和旁路，按真实 ABI 选取。
- 同时覆盖原生可用、缺能力和明确不支持三种结果。测试接缝时保留实际构造、公开分发和最终读取，避免 mock 被验证的边界。新测试放入 [matrix](../../../hcu/matrix/)，避免收集阶段启动服务或退出进程。
- 热路径不把设备数据转回 Python 做门控。图内避免 `.item()`、动态长度索引与临时主机同步。缓存编译结果时重新绑定当前指针、stream、grid，不能沿用上次请求的结果或状态。
- 新选项就近记录读取时机、默认值、覆盖优先级、关闭方式和日志。按[回归矩阵](validation.md)测试开、关、未设置和不符合条件的输入。未完成专项验证的优化保留原路径。
