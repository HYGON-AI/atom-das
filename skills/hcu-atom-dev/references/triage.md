# 按症状找到第一次分歧

先保存用户的启动参数、环境、日志和一条失败请求。按请求 ID 对齐输入 token、采样、前缀命中、分块、调度位置、输出 ID、原始文本和 finish_reason。一次只改变一个条件。每次缩小范围都保留能复现的最小输入，最后回到原配置。

## 进程、导入和卡死

| 观察 | 下一步 |
|---|---|
| 父进程正常，EngineCore 缺符号 | 跑[父子检查](startup.md)，再对照失败 worker 的 sys.executable、sys.path、首次绑定位置和首条异常。`armed` 但没有预期行为时先查模块是否已导入、hook 是否无返回说明、条件是否满足 |
| import 成功，调用时报 NotImplementedError | 查真实函数归属、模块 `__dict__` 和 finder。新进程用 `ATOM_COMPAT_STRICT=1` 暴露缺失模块。区分必须保留 ImportError 的可选路径和需要实现的必经路径 |
| SGLang 可响应但行为像内置模型 | 检查首次注册失败、实际模型类、目标和草稿后端、权重映射、原始 processor 与 [组合桥](qwen4.md)。HTTP ready 只能证明服务可用 |
| 第一次 H2D 成功，第二次报参数个数不符 | 查 [PackedCopy.submit](../../../hcu/adapter/atom_adapter/h2d.py) 的 compiled handle 重用。比较连续两次不同 grid。保留 JIT 二进制缓存和复用 launcher 是两个决策 |
| 一个 rank 超时，其他 rank 在 collective 等待 | 查所有 rank 最早退出、异常、OOM、JIT 锁和设备映射，确认进程仍在。再按序号对齐通信组、操作、dtype、shape、stream 和空批路径。检查 FFN、模型边界及前序包装是否重复归约、漏归约或提前返回。保留同一 TP 配方验证 |

## 单 token 乱码或首步错答

1. 固定合法输入 ID、模型修订、分词器和 greedy。记录同一步完整 logits 或候选与间距。按 embedding、逐层残差、attention、MoE、norm、LM head、采样找**输入仍一致而输出首次失真**的位置。抓取原地写入前的副本，按 rank 保存真实切片。
2. 若 MoE 输入接近，先分开比路由 ID 和权重。路由一致后查 [post-load](../../../hcu/adapter/atom_adapter/moe_layout.py) 与 [读取布局](../../../hcu/adapter/aiter_adapter/moe/layout.py)。gfx936/938 未量化 BF16 案例中，固定提示 ID 760，只改变最后的 shuffle，首层 MoE 输出与参考的余弦从约 −0.052 变为 0.999985。这个例子用于选择观测点，不能把它当成其他模型的阈值。
3. 保持 padding 与补零相同，串起真实 post-load 和 fused_moe，用独立 FP32 计算验证。检查 `prepared` 签名和实际入参、精确类型、all-to-all、`fused_experts` 及 `is_shuffled`。旁路要证明仍走原方法。量化模型另按 [W8A8 分片](qwen4.md)检查。
4. 若 logits 一致而 ID 不同，先查 [greedy 采样](../../../hcu/matrix/test_greedy_topk.py)。两行不同并列位置、`tie="low"` 下 k=1 应为 `[[1], [0]]`，k=2 用 gather 对值。分清词表、专家路由、QSA 窗口三类 top-k。

## 单跑正确，混批或长短请求失败

- 选预期首 ID 不同的 A、B，比较 A、B、[A,B]、[B,A]。记录同一次 prefill 的请求 ID、已完成量、新增长度和 decode 有效行数。客户端并发不保证同批，未合批另计，重试规则只看调度。
- logits 已分歧时，按同一请求位置比较 KV 块表、slot、位置、QSA 选择、投影行数、HC 残差和 GDN 状态。用 [4,15] 交换顺序，补 [32,33]、[63,64,65]、[96,4,1,15] 和更长的分块输入。观察前缀命中后实际行数。只在 gfx938 合格配置用 [REQUEST_SHAPES](qwen4.md) 作开关对照。
- 分开算三种结果。**混批稳定性**逐请求与同版本单跑比完整 ID。**固定历史**每步喂相同参考前缀，比下一 ID 和 top-2 间距。**自由生成**报首个分叉、相同前缀长度、整条答案和结束原因。分叉后输入已变。历史上两组对参考都命中 77/80，仍有不同的单跑与合批结果。

## 仅 Graph、MTP 或状态复用出错

1. 固定请求先比 eager 和图，预热后 capture，首次 replay 建立基线，原地址写入不同输入再 replay，换 batch 后回到原大小。记录实际图命中、输出地址、有效前缀、尾部哨兵和跨流复制依赖。临时关闭图只能帮助定位。
2. MTP 对照普通解码、投机 eager、投机图。查 draft、verify、接受长度、拒绝后的提交位置与下一步状态。检查 greedy `output_idx` 是否返回原缓冲，int32 ID 能否 scatter 到 anchor。不要仅看输出文本或参数被解析。
3. QSA 检查分页地址、窗口左端点、并列顺序、压缩组和不足一组的尾巴。比较主 KV、index、draft 的实际 dtype、格式、scale、读写与块数。GDN 检查初始/末状态、checkpoint、未使用槽和写回次序。双插件再比较逐步快照与 ReplaySSM 游标。
4. 只在复用时失败，就交替不同请求和长度，做清空与复用、关闭与开启前缀命中对照。确认读到的是本轮数据，释放或取消后没有跨请求残留。

## 评测突然掉分

先复核协议和评分器。历史 few-shot 案例中，单独编码的 `\nQ:` 在生成里可能以双换行 token 开头，按 ID 尾部匹配的 stop 没有触发，评分器又取了下一示例的答案。保存流式原文、stop 与实际分词，核对跨块边界、截断、模板、thinking、答案提取和超时。若用客户端累积文本截断，另报服务端实际行为。评分进程也可能因全局 .pth 导入 GPU 库而超时。不要把改评分口径当成模型修复。
