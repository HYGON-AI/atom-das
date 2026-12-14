# ADR 0001: 上游 ATOM 在仓库内，pin 记在 `0a313c5b7`

- **状态**：生效（2026-12-11 修订：单仓库，ATOM 树在根、适配层在 `hcu/`）
- **日期**：2026-12-10

## 决定

本仓库 `atom-das` **就是 ATOM 加上一层 HCU 适配**：

```
atom-das/
├── atom/ atomrl/ tests/ tools/ ...   # 上游 ATOM 树
└── hcu/                              # 本项目的 HCU 适配层
```

上游基线固定在 `0a313c5b7770d07eec91302d0eff091678b5ac3f`（v0.1.11-168，2026-12-11）。
`hcu/scripts/upstream.py` 校验**当前实际运行的那棵树**的 HEAD：

```bash
cd hcu && python scripts/upstream.py                        # 不匹配只 WARNING
ATOM_COMPAT_STRICT=1 python scripts/upstream.py             # 不匹配返回 1
```

`ATOM_ROOT` 仍然可用：指向另一棵 ATOM 树时，校验与运行都用那棵树，便于在不改动本仓库的前提下
试新版本。

pin 的来源随位置而变：**仓库内的树读根目录 `UPSTREAM` 标记**（本仓库的 HEAD 是自己的历史，
不是 ATOM 的），**指到外部树时读那棵树的 git HEAD**。

## 理由

1. 分发与开源需要**一个可 clone 的仓库**：克隆下来就是能跑的 ATOM + HCU 适配，不需要
   "再去找一份 ATOM、版本还得对上"。
2. 但"哪些是我们的、哪些是上游的"必须一眼可辨，所以边界是**目录**而不是补丁：根目录是上游树，
   `hcu/` 包含运行时适配层，见 ADR 0002。
3. 早期曾把上游作为外部 checkout（`ATOM_ROOT` 指向 `../ATOM`），也曾 vendor 到
   `upstream/ATOM`。前者不适合开源分发；后者在同一个仓库里放两份 400 MB 的树，回答不了
   "跑的到底是哪份"。单仓库 + `hcu/` 边界同时解决这两个问题。

## 约束

- 适配逻辑集中在 `hcu/`。升级时保留上游归属说明、输出文案调整和对应测试。
- 升级上游 = 用新版本替换根目录树（单独一个 commit，不与功能改动混在一起），同步修改
  `hcu/scripts/upstream.py` 的 `PIN`，并重跑 `hcu/scripts/import_probe.py --baseline`，
  差异逐条解释。
- 根目录 `LICENSE` 保留上游 ATOM 的 MIT 原文，适配层按 Apache-2.0 发布（`hcu/LICENSE`），来源与版本记在根目录 `UPSTREAM` 与 `THIRD_PARTY_NOTICES.md`。

## 校验

- 容器以 root 跑在别的 uid 的 checkout 上，git 会以 "dubious ownership" 拒绝；校验用
  `-c safe.directory=*`（只作用于这一次调用），git 不可用时回落为直接读 `.git/HEAD`。
- `bootstrap.install()` 只把结果记进 `aiter.__atom_compat_added__["upstream"]`，不抛异常：
  它在容器里每个解释器启动时都会跑，包括永远不加载 ATOM 的那些。

## 升级流程

```bash
cd /path/to/atom-das
# 在独立升级分支同步上游，保留本仓的归属文件和适配层
rsync -a --delete --exclude '/hcu/' --exclude '/.git/' --exclude '/UPSTREAM' \
  --exclude '/THIRD_PARTY_NOTICES.md' --exclude '/licenses/atom.LICENSE' /path/to/new/ATOM/ ./
# 更新 UPSTREAM、许可证副本和来源清单，重新应用 README、输出及测试的本地改动
sed -i 's/^PIN = .*/PIN = "<new commit>"/' hcu/scripts/upstream.py
python hcu/scripts/import_probe.py --baseline > /tmp/after.txt
diff work/logs/import-baseline.txt /tmp/after.txt
```
