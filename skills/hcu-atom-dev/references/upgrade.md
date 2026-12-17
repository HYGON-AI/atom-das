# 升级 ATOM、AITER 或组合依赖

## 固定三组来源

在实际工作树记录 atom-das SHA、未提交差异、[导入的 ATOM](../../../UPSTREAM) 与目标官方 SHA。另列 AITER Python、扩展、DTK、Triton、BoltOps、FlyDSL，组合部署还要列 SGLang、adapter 和两插件。先查目标是否已经包含旧改动。只有确定目标版本后才更新 pin。

`atom-das` 从一次 ATOM 导入建立独立历史。对同仓适配分支比较 merge-base 增量与最终树，对不同历史的 ATOM 在官方仓对比两个官方 SHA。以下命令只读，变量为本次指定的来源。

```bash
git status --short --branch
git rev-parse HEAD
old=$(awk '$1=="commit:" {print $2}' UPSTREAM)
target=$(git -C "${OFFICIAL:?}" rev-parse --verify "${TARGET_REF:?}^{commit}")
git -C "$OFFICIAL" diff --name-status "$old" "$target"
git diff --name-status "${BASE:?}...HEAD" -- hcu
git diff --name-status "$BASE" HEAD -- hcu
git diff HEAD -- hcu
```

外部源码未包含旧对象时先补齐来源或比较已核实的快照，明确审计范围。分支名会移动，按固定 SHA 查 `git show`。对外部 checkout 试跑时从中性目录启动，显式设置 `ATOM_ROOT`，核对实际 import 来源。升级试跑的 pin 差异应解释，不能提前修改 pin 消除提示。

## 从现有分支追溯实现

下表是 `7528719` 合入时的历史定位点。用 `git show <提交> -- hcu` 找原反例，再在当前树核对后续覆盖。浅克隆缺少对象时直接查当前文件。若有同批开发记录，可按右列文件名查实验设计和原始日志，运行时不依赖这些材料。

| 历史提交 | 要查的决定 | 工作目录记录 |
|---|---|---|
| `34b8371`、`88a2283` | int32 greedy 与 TP2 混批条件是两个独立修复 | `DEVLOG.md` 第 14、17、19 节 |
| `8f7cdc1`、`dce3ef8` | 3 行专家尾块，GDN WY 和输出融合 | `gfx938-aiter-1215/prefill/REPORT.md`、`gfx938-aiter-1215/wy1216/REPORT.md` |
| `c2edcff` | 双插件注册、权重映射、卷积窗口和 ReplaySSM | `sgl-atom-nmz47-1216/branch/REPORT.md` |
| `991d4f8` 至 `d0b1ea4` | 将发行版 AITER 缺少的能力收进本仓，缩小 GEMM 与启动作用域 | `atom-local-aiter-1216/REPORT.md` |
| `c263ff6`、`de238d5` | 先查双请求，再查长短四路的 HC、GDN 和启动器复用 | `tp2-mixed-1217/REPORT.md`、`tp2-wide-1217/REPORT.md` |

## 按消费者决定取舍

| 变化 | 检查 | 处置依据 |
|---|---|---|
| AITER 新增同名符号 | 真模块、签名、dtype、`out=`、非连续输入、布局、错误语义、Graph | 同行为实测通过后让原生接管。旧版本仍在支持范围则保留条件兼容 |
| ATOM 模型或调度器改写 | 实际构造、导入别名、元数据生命周期、权重映射、FFN 出口、归约归属 | 已由上游写回或通信的步骤不能再执行。调用点搬迁同步更新 posthoc 目标和旁路 |
| Triton、FlyDSL、BLAS、BoltOps 更换 | 编译参数、缓存键、动态 grid、流、构建、方案 ID 与真实内核 | 不直接放宽版本保护。先验证原生旁路，再单独验证新构建的候选 |
| SGLang/插件变化 | 入口 metadata、模型类、草稿、注册顺序、GDN 窗口、commit | 独立与组合分别验证。保留前序包装，检查升级后有效方法 |

对每项记录 `旧实现和调用点 | 新实现与差异 | 接管 / 窄化 / 保留 / 移除 / 待核实 | 退出条件 | 反例与证据`。静态文件命中、导入成功、Hook 注册与运行结果分别记录。尤其检查未导入的原生子模块是否仍被 `SUBMODULES` 占用，以及 [GEMM 原生接管条件](../../../hcu/compat/aiter/atom_compat/tuned_gemm_compat.py)是否满足。

## 按升级范围复验

- 仅换依赖时保持 ATOM pin。固定同一 ATOM 和配方，分开测发行版与候选 AITER。历史上仓内适配已能独立对接发行版，不应默认依赖外部开发分支。Python 源码一致还需核验实际扩展与 ABI。
- 确认升级 ATOM 时按 [ADR 0001](../../../hcu/docs/decisions/0001-upstream-pin.md) 单独同步上游。保留 HCU、技能、CI 和来源记录，复核[第三方声明](../../../THIRD_PARTY_NOTICES.md)列出的本地调整。同步 `UPSTREAM`、`upstream.py` 的 PIN、版本、许可与基线说明。
- 前后同条件运行[导入扫描](startup.md)，比较模块分母、新增和消失的失败项。按[回归矩阵](validation.md)选测实际消费者，补测真实 worker、图回放、状态和目标服务。保留上一个已验证版本与配方。未运行或仅降级通过的范围单列。
