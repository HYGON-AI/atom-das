# ADR 0002: 兼容层放在本仓库，用启动期注入

- **状态**：生效
- **日期**：2026-12-10

## 背景

ATOM 有 228 个文件在**模块顶层** `from aiter import ...`。aiter-das 缺少其中一部分符号与整棵子树。
候选方案有三个：改 ATOM 的 import 点（321 处）、把兼容层合进 aiter-das、在启动期注入。

## 决定

兼容层放在本仓库 `compat/aiter/atom_compat/`，通过 `.pth` 在**解释器启动时**注入到 `aiter`
命名空间。不合并进 aiter-das。

## 理由

1. 改 ATOM 的 321 个 import 点会让 diff 立刻超过 3K 行，`git rebase` 上游变成不可维护。
2. aiter-das 是独立仓库、独立发布节奏，合并进去会引入跨仓同步成本（调研报告 §7.3 的原始建议已按此调整）。
3. 注入是纯加法，且**可观测**（`aiter.__atom_compat_added__`）。

## 实现要点

1. **只对缺失的名字动手**：`hasattr` 已有的跳过，未来 aiter-das 实现了同名符号会自动接管。
2. **不替换 `sys.modules['aiter']`**：整模块替换会让 `isinstance` 跨模块失效
   （ATOM `linear.py:774` 注释已记录该坑），且调试时不可见。
3. **两处例外需要"替换"而非"新增"**：
   - `aiter.dtypes.fp8`：gfx936 上是 `torch.uint8`，ATOM 需要 float8。见 ADR 0003。
4. **兜底 finder**：`sys.meta_path` 末尾追加，只对真实不存在的 `aiter.*` 子模块伪造一个
   "调用即拒"的模块。必须 append（真实 finder 先跑）。
5. **`BYPASS` 清单**：ATOM 自带 `try/except ImportError` 兜底的模块（如
   `aiter.ops.triton.utils.fast_launch`）**必须让它 import 失败**，否则兜底被跳过、错误推迟到
   `fast_launch(...)` 调用时在模块级炸开。这是踩过的坑。

## 注入时机

`.pth` 而不是入口脚本，因为 **EngineCore 是 spawn 出来的子进程**，不经过我们的入口。
子进程同样读 `.pth`，所以这是唯一能全覆盖的位置。

## 后果

- 部署时多一个 `.pth` 文件要装（见 `scripts/install_hook.sh`）。
- 任何"import 成功但一调就炸"的符号都带明确错误信息，不会静默产生错数。
- `ATOM_COMPAT_STRICT=1` 可关掉 finder，用于移植新路径时暴露真实缺失。
