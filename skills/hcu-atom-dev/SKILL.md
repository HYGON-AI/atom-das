---
name: hcu-atom-dev
description: 在 atom-das 开发或评审 HCU 适配时使用。覆盖 ATOM 与 aiter-das 的符号和签名兼容、算子实现、spawn 导入钩子、权重布局，以及 HCU 上的混批精度、Graph 和 MTP 回归定位。
---

# ATOM on HCU 开发指南

先写出一个能区分修复前后的例子。比如“两个请求各自 greedy 正确，合批后第二行拿到第一行的 ID”。固定输入、预期、实际结果和触发条件，再沿 ATOM 调用点追到最终读取张量的实现。记录形状、stride、dtype、设备、原地写入和返回值，涉及并行时标明每个 rank 持有的部分。

## 选择改动位置

仓库根目录的 ATOM 源码来自 [UPSTREAM](../../UPSTREAM)。HCU 差异集中在 [hcu/](../../hcu/README.md)，保持上游源码零改动。确实无法外置时按 [patches 约定](../../hcu/patches/README.md)说明原因。以下路径相对 `hcu/`。

| 观察到的缺口 | 入口 | 需要证明的行为 |
|---|---|---|
| ATOM 导入的 aiter 名称缺失 | `compat/aiter/atom_compat/__init__.py` 的 `REGISTRY`、`SUBMODULES`、`MODULE_ATTRS` 分别处理顶层属性、子模块、模块内属性 | 复现调用方的实际 import 写法。已有原生符号时保留其对象身份 |
| 名称存在，关键字不兼容 | `compat/aiter/atom_compat/signature_compat.py` | 用签名探测。只消去语义等价的值，如旧 RMSNorm 的 `use_model_sensitive_rmsnorm=0`。非等价值明确拒绝，原生支持时直通 |
| 需要实际数值实现 | 在 `adapter/aiter_adapter/` 实现，由 compat 选择入口 | 独立参考验证结果和写回。没有等价实现时抛出带算子名的 `NotImplementedError`，避免返回占位张量 |
| ATOM 自身的加载或执行逻辑需要调整 | `adapter/atom_adapter/` 的 `posthoc.install(target, hook)`，从 `bootstrap.install()` 注册 | 限定架构、能力和具体调用路径。未命中时保留原路径，覆盖重复安装和旁路用例 |

升级 aiter-das 后重跑原生路径与缺能力路径。区分补名和有条件包装，检查过时的包装能否撤掉。不要用版本号替代实际能力检查，也不要整体替换 `sys.modules["aiter"]`。

## 确认改动抵达消费者

1. 从 [bootstrap.py](../../hcu/bootstrap.py) 检查注册顺序。ATOM 在模块顶层绑定 aiter 别名，事后替换模块属性可能漏掉已绑定的调用者。EngineCore 经 spawn 启动，父进程手工安装无法证明子进程已加载。
2. 区分三个时点。启动摘要 `aiter.__atom_compat_added__` 中的 `armed` 表示已注册。目标模块执行后检查 `posthoc.applied` 或对应的 `[hcu]` 日志。最后用真实输入确认消费者走到了目标分支。已导入的模块不会因注册新钩子而重新执行。
3. 按[环境与回归检查](references/validation.md)运行相关反例、旁路和原始请求。遇到乱码、串行正常但混批错误、图回放异常或性能退化时，按[故障定位](references/triage.md)缩小范围。

交付时写清触发条件、受影响和保留的路径、修复前后对照、可复现命令及未覆盖项。历史报告可用于设计反例，验收结论以当前版本的实测为准。
