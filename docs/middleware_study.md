# DeerFlow 中间件与上下文工程：源码实测笔记

> 个人工作笔记，用于记录对 `bytedance/deer-flow`（harness `2.3.0.dev0`，base `56370da`）
> 中间件链的实测结论。**不提交上游**，只作为方案设计与面试复盘的依据。
>
> 所有行号对应当前 checkout；引用时以文件与函数名为准，行号会随上游变动。

---

## 1. 中间件链：顺序即行为

链的构建分两处：

- `agents/middlewares/tool_error_handling_middleware.py::_build_runtime_middlewares`
  构建 lead 与 subagent **共享**的基座。
- `agents/lead_agent/agent.py::build_middlewares` 在其上追加 lead 独有部分。

`middlewares/AGENTS.md` 把顺序规则写死了，几条最关键的：

| 规则 | 含义 | 对改造的影响 |
| --- | --- | --- |
| 第一个中间件是最外层 model wrapper | `input_sanitization` 在最前，保证内层（含重试）看到已净化的消息 | 新增的 model 层改造要插在中段，不能抢在最前 |
| lead 与 subagent 链**故意不同** | subagent 跳过 lead-only 部分；config 声明的中间件必须由两个 builder 各自显式声明 scope | B3 要跨 subagent 共享，必须挂在**基座**里，不是 lead-only |
| tool wrapper 嵌套 | receipts 包住 authorization/audit/write 检查；progress 包住 error handling | 缓存命中仍要产生 receipt，否则回执校验会断 |
| model 重试会重跑内层 wrap | `llm_error_handling` 重试抛错与空 stop 响应 | 缓存/警告的"取走"必须可回滚 |

**改写消息的四条硬规则**（违反任何一条，PR 都过不了）：

1. 注入或改写**留在 state 里**的消息 → 必须带 `provenance_kwargs()`。
2. 改写 tool result → 必须 `append_tool_transform`，观察者只从 trail 分类 raw→visible 变化。
3. **state 与 UI 保留原始结果**，model-facing projection 每次请求重建；receipt hash 与 UI 读存储值。
4. 删 tool call 必须用 `clone_ai_message_with_tool_calls`，只改 `tool_calls` 会留下 content 里的块。

---

## 2. 上下文与 token 的四层

| 中间件 | 作用 | 已知边界 |
| --- | --- | --- |
| `tool_output_budget_middleware` | 大工具输出落盘 + `synopsis`；`elide_superseded_writes` 把被覆盖的 `write_file` 内容换成占位符 | elide **默认关闭**，因为它改写历史前缀（AGENTS.md: "rewrites earlier request prefixes"）；`#7319` 指 `write_file` 拒绝写回占位符 |
| `token_budget_middleware` | 单轮 token 熔断 + `consume_stop_reason` | 与 loop detection 的 stop reason 契约同构 |
| `token_usage_middleware` | 每步 usage 日志 + `TOKEN_USAGE_ATTRIBUTION_KEY` 的 step 归因（tool actions / todo / step kind） | 归因里**没有**缓存经济维度，改造点在此 |
| `summarization_middleware` | 触发式压缩：`_partition_messages` + cutoff + 摘要替换；`_preserve_required_context` 保关键上下文 | 压缩必然全量重写前缀；`_before_summarization_hooks` 是唯一的"改写前"入口 |

`durable_context_middleware` 负责把委派与技能名在压缩后重新注入；`dynamic_context_middleware`
负责记忆召回，其注释明确要求 session 段内容不可再变以稳定前缀缓存。

---

## 3. 循环检测的三层

`loop_detection_middleware`（原版 1094 行）的判定结构：

```
Layer 1  identical_call_set : (call_hash, result_hash) 计数，warn 3 / hard_limit
Layer 2  per-tool frequency  : 只观察，永不 warn / stop
```

原版的关键实现细节（**很多二次开发会漏读**）：

- `_hash_tool_calls` 对整批调用做 md5，所以一次响应里多个 tool call 是一个 key。
- `_normalized_read_range` 把 `read_file` 的行窗归一化，顺序翻页不会因行号不同而漏判或误判。
- `_tool_result_hash` + `_predict_result_hash`：当前调用尚未执行时，用最近一次同 `call_hash`
  的观测**预测**其结果，下一轮再落定。这是 k=2 乒乓能被部分抓住的原因。
- `written_paths` / `_FILE_WRITE_TOOLS`：成功的写会让同路径旧读的预测失效。
- `_ERROR_RESULT_HASH = "error"`：**所有**错误结果共用一个 digest —— 这是误报来源
  （`ImportError` → `AssertionError` 被判成同一停滞）。

改造后在原结构上加了 Layer 3，`detection_layer` 取三个值之一：

`identical_call_set` / `pingpong_cycle`（warn 2 cycles，hard 3）/ `jitter_stagnation`（warn 3，hard 5）。

两条设计约束：

- 乒乓不能挂 `_CallObservation.key`（`(call_hash, result_hash)`）——抖动场景 `call_hash` 每次都变，
  `count` 恒为 1，且 warn 去重与 hard limit 都按 key 记账，改 key 会打乱阈值时序与
  `reset()` 语义。因此独立 `cycle_signature()` / jitter 通道。
- jitter 不覆盖 `read_file`：顺序分页天然"参数近同"，必须排除，否则误报率直接爆掉。

---

## 4. 模型层：缓存字段怎么来的

`models/patched_deepseek.py` 把 DeepSeek 原生 `prompt_cache_hit_tokens` 解析进
`usage_metadata["input_token_details"]["cache_read"]`。这是所有缓存经济分析的唯一数据源。

`token_usage_middleware` 改造后新增：

- 每步 `cache_read_tokens` / `cache_hit_rate` / `cache_bust_suspected`；
- run 级 `summarize_prompt_cache_economics`：累计命中率、有效账单成本、bust 步列表；
- bust 判定用三条同时成立：输入 ≥ 1024 token、上一步命中 ≥ 40%、命中率跌幅 ≥ 35%。

---

## 5. 扩展契约

`packages/extension-api`（独立包，harness 依赖它而非反向）提供：

| 契约 | 用途 |
| --- | --- |
| `plugins` / `ActionContext` / `BackendAction` | 插件注册、状态查询 action |
| `placement`（`AgentScope`、`Placement.MODEL_LOGICAL`） | 中间件插到 lead 还是 subagent、内层还是外层 |
| `compaction.ContextCompactionObserver` | 压缩**完成后**的事后通知（不能改结果） |
| `provenance_kwargs` / `read_provenance` | 服务端注入消息的标记 |
| `tool_transform`（本次新增） | 扩展侧记录 tool result 改写的 trail，与 host 同一格式 |

实测结论：`compaction` 只有 observer，若要影响压缩**前**的行为，只能挂
`summarization_middleware` 的 `_before_summarization_hooks`（同步，可拦截）。

---

## 6. 三个缺口的定位证据

| 缺口 | 证据 | 落点 |
| --- | --- | --- |
| 朴素裁剪打崩前缀缓存 | 离线 100 busts / 命中率 26.8% / 成本 +73%（`naive_per_turn_prune`） | 扩展 `deerflow-extension-cache-aware-context`（Extension-First） |
| 只检测完全相同参数 | Layer 1/2 的 key 与 `_ERROR_RESULT_HASH` 折叠 | 在 core 深化 `loop_detection_middleware` |
| 跨轮/跨 subagent 无只读缓存 | benchmark B3 基线 0/30 命中 | 新增 `tool_result_cache_middleware`（shared base chain） |
| Turn 2 系统消息被追加导致 bust | `v0-baseline` 4 busts → 修后 0 | `tool_error_handling_middleware` 在 Turn 1 就注入 contract |

---

## 7. 评测方法与已知边界

- 离线 benchmark 用 `DeepSeekPrefixCacheSimulator` 模拟 **64-token block 前缀缓存**，
  计价按官方 CNY（2.0 miss / 0.2 hit / 3.0 out 每 1M）。
- 前置假设必须写进报告：模拟器是模型不是测量；Qwen 实测探针与 DeepSeek 语义不同。
- 摊销规则 `net_roi = (H+1)·α·ΔT − (1−α)·T_after`：DeepSeek 下 α=0.1，
  **剩余轮数不足约 10 轮时裁剪必然亏**。这是 12–16 轮数据集上 epoch 组跑输 baseline、
  32/40 轮数据集上反超 14% 的全部原因。
- 因此评测集必须包含长轨迹，否则测到的是 `force_prune_tokens` 天花板，不是策略本身。

## 8. 一句话可复述的面试版

> DeerFlow 的中间件链是"顺序即行为"：sanitization 在最外层保证内层看到净化后的输入，
> receipts 包住授权与写入检查，summarization 压缩后由 durable-context 把委派与技能名补回来。
> 上下文侧的三个已知缺口是：改写历史前缀会让 DeepSeek 的自动前缀缓存失效（所以 elide 默认关）、
> 循环检测只认精确哈希、以及跨 subagent 没有只读工具缓存。我分别用 Extension-First 的
> epoch 批量裁剪、core 里的三层检测、和共享基座上的缓存中间件补上了这三处，并用离线
> 确定性基准量化了收益与边界。