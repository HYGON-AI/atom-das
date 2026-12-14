# 第三方与外部来源清单（THIRD_PARTY_NOTICES）

> 本文件登记仓库内非本仓原创的源码来源（HYGON 开源合规规则
> `hygon-open-source-v1.7` §4 要求）。内部与外部项目的许可证副本见
> [licenses/](licenses/)。新增移植/借源代码时同步登记本表。

根目录 ATOM 代码采用 [MIT](LICENSE)，[hcu/](hcu/) 适配层采用 [Apache-2.0](hcu/LICENSE)。各子项目的独立许可见下表。
仓库根目录下的 ATOM 代码树来自上游 MIT 项目，其版权与许可声明按 MIT
要求逐字保留，见下。

## 1. 外部开源项目

### ATOM（MIT）

- 项目：ATOM (AiTer Optimized Model)，Copyright © Advanced Micro Devices, Inc.
  All rights reserved.
- 仓库：<https://github.com/ROCm/ATOM>（MIT）
- 上游基线：`0a313c5b7770d07eec91302d0eff091678b5ac3f`（`v0.1.11-168`，
  2026-12-11 导入；见 [UPSTREAM](UPSTREAM)）
- 引入方式：**整树导入**。仓库根目录下的 `atom/`、`atomrl/`、`docker/`、
  `docs/`、`recipes/`、`scripts/`、`tests/`、`tools/`、`README.md`、
  `pyproject.toml`、`setup.py` 等均来自上游
- 许可证原文：[licenses/atom.LICENSE](licenses/atom.LICENSE)（MIT，逐字保留）
- HYGON 修改：根目录 README 补充来源说明，调整上游诊断、运行日志、异常提示、示例输出及对应测试。
  HCU 适配层位于 [hcu/](hcu/) 子目录，
  按 Apache-2.0 发布（见 §2）。上游升级方式见
  [hcu/docs/decisions/0001-upstream-pin.md](hcu/docs/decisions/0001-upstream-pin.md)

上游 ATOM 树内另有若干其自带的嵌套许可证文件，一并原样保留：

| 路径 | 许可证 | 说明 |
|---|---|---|
| `atomrl/LICENSE` | MIT © Advanced Micro Devices | 上游 atomrl 组件 |
| `atomrl/LICENSE-APACHE` | Apache-2.0 | 上游 atomrl 双许可声明 |
| `atomrl/lumen/LICENSE` | MIT © Advanced Micro Devices | 上游 lumen 组件 |
| `atom/mesh/LICENSE` | Apache-2.0 | 上游 mesh 组件 |
| `atom/mesh/proto/licenses/envoy.txt` | Apache-2.0 | 上游 vendored proto 依赖 |
| `atom/mesh/proto/licenses/grpc.txt` | Apache-2.0 | 上游 vendored proto 依赖 |
| `atom/mesh/proto/licenses/pgv.txt` | Apache-2.0 | 上游 vendored proto 依赖 |
| `atom/mesh/proto/licenses/xds.txt` | Apache-2.0 | 上游 vendored proto 依赖 |

## 2. 本仓原创代码

[hcu/](hcu/) 目录下的全部代码为本仓库原创，
Copyright (c) 2026 Hygon Information Technology Co., Ltd.，
按 Apache-2.0 发布，逐文件带 SPDX 许可头。

该目录实现 ATOM 在 HCU（DTK/HIP）上的适配层：

- `hcu/compat/` —— 向 `aiter` 命名空间补齐上游 ATOM 期望的符号与签名
- `hcu/adapter/` —— 上游算子缺失处的 Triton 实现，及 ATOM 侧的运行时钩子
- `hcu/scripts/`、`hcu/matrix/`、`hcu/docs/` —— 启动、探测、验证与决策记录

## 3. 运行时依赖（不随本仓库分发）

以下组件由运行环境提供，本仓库不包含其源码或二进制：

| 组件 | 说明 |
|---|---|
| `aiter`（aiter-das） | HCU 算子后端，由容器镜像提供 |
| `torch` / `triton` | DTK 发行版提供 |
| FlyDSL | Hygon 提供的 wheel，按需安装 |
