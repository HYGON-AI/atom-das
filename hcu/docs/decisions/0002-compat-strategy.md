# ADR 0002　解释器启动时安装 ATOM 兼容层

- 状态为生效。原始决定日期为 2026-12-10。
- 2026-12-17 修订，纳入 W8A8 独立服务与双插件的私有启动入口。

## 原因与决定

ATOM 多处在模块顶层绑定 AITER 符号，EngineCore 又由 spawn 启动。
仅在父进程的入口替换属性会遗漏子进程和已绑定的别名。
在导入 ATOM 前由 [bootstrap](../../bootstrap.py) 安装本仓适配，
让部署环境继续提供实际的 AITER 包和编译扩展。

## 启动范围

- 独立 W8A8 服务和 Qwen4 双插件使用各自的进程私有 sitecustomize，
  覆盖模块启动和 spawn。两种入口的安装顺序及检查命令见
  [启动与来源](../../../skills/hcu-atom-dev/references/startup.md)。
- 普通 ATOM 可以显式前置 standalone 目录。专用环境也可使用
  [install_hook.sh](../../scripts/install_hook.sh) 安装环境级 `.pth`。
  后者影响该环境所有正常加载 site 的解释器，包括与推理无关的客户端。
  私有入口不会阻止此前已执行的 `.pth`。

## 兼容边界

1. 注册表优先补缺失名称，保留真实 `sys.modules["aiter"]`。旧签名、dtype、
   attention 和路由兼容可能有条件地包装或覆盖已有属性。
2. [finder](../../compat/aiter/atom_compat/finder.py) 排在真实查找器之后，
   未实现的占位函数在调用时拒绝。保留 ATOM 自带的 ImportError 回退，
   例如 `aiter.ops.triton.utils.fast_launch`。`ATOM_COMPAT_STRICT=1`
   可在新进程禁用此 finder，其他显式适配仍会安装。
3. [posthoc](../../adapter/atom_adapter/posthoc.py) 处理首次导入完成后的绑定。
   `aiter.__atom_compat_added__` 提供启动摘要。实际选中哪条路径还需核对消费者。
   具体选位与反例见[开发指南](../../../skills/hcu-atom-dev/references/development.md)。
