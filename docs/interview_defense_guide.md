# DeerFlow 2.0 工程改造与 Multi-Agent 落地：面试 20 问深挖攻防手册与中英文简历模板

> 本手册基于 `LI123777/deer-flow`（分支 `feat/middleware-efficiency`，基于 `bytedance/deer-flow` harness `2.3.0.dev0` / base `56370da54a5c`）完整源码改造、740+ 项自动化回归与离线/真机 DashScope（`qwen-plus` / `qwen-flash`）实测数据编写，供 AI 应用开发 / Agent 基础设施工程师面试复盘使用。

---

## 一、项目 30 秒电梯演讲（面试开场白）

我在字节开源的 **DeerFlow 2.0（LangGraph + 多 Agent 运行时）** 上，围绕长程多步 Agent 的**成本治理、并发可靠性、跨 Subagent 协同与垂直业务落地**做了四层深度改造，并构建了离线确定性 + 真机千问 API + GitHub Actions 隔离构建的全链路闭环：
1. **Prompt-Cache 治理与全链路遥测（Bug 修复 + B1 扩展 + Gateway 闭环）**：先挖出并修复了上游 `ToolErrorHandlingMiddleware` 第 2 轮改写 `SystemMessage` 引发的 KV 缓存击穿；基于 `deerflow-extension-api` 实现 ROI 摊销 Epoch 分批裁剪与运行时 $p_{\text{hit}}$ 自适应扩展，并补齐 `PatchedChatOpenAI` 非侵入式显式 `cache_control` 断点投影、进程共享 `PromptCacheTelemetryStore`、Gateway `token-usage` 实时查询 / `DELETE /threads/{id}` 线程级回收与 `DeerFlowClient.stream()` `cache_read_tokens` 统计。
2. **多层停滞检测与跨 Subagent 失败经验黑板（B2）**：升级 `LoopDetectionMiddleware` 支持写边界异常类进度识别、多工具乒乓循环与发散命令同错停滞（离线召回 66.7% -> 100%、误报 25% -> 0%，真机停滞任务费用降 70.9%）；新增线程级 `SubagentFailureBlackboard`，通过尾部请求级 `HumanMessage` 将停滞教训共享给兄弟 Subagent（零 `SystemMessage` 漂移、写文件后自动失效）。
3. **分布式并发工具缓存与写屏障（B3）**：针对并行 `[str_replace, read_file]` 实测竞态，在 `ToolResultCacheMiddleware` 实现写前+写后双重失效、在途写屏障、同步/异步 Singleflight 合并与零热路径 I/O 的 VCR 录制回放；进一步抽离可插拔后端协议，实现基于 6 段原子 Lua 脚本的 `RedisToolResultCacheBackend`（fail-open 降级 + `asyncio.to_thread` 非阻塞卸载）。
4. **Extension-First 垂直标杆落地与三臂真机消融（`repo-auditor`）**：独立开发零 `deerflow.*` 内部导入的 `deerflow-extension-repo-auditor` 扩展包（Python AST 依赖图分层 + 共享热点文件识别 + SQLite WAL 事务看板与 `exit_code == 0` 强验证门禁），GitHub Actions Ubuntu + `uv` 隔离 wheel 构建 27s 一次通过；真机 DashScope 三臂消融（`qwen-plus` Fixer + `qwen-flash` 并行只读 Explorers）实现 **44.4% B3 缓存命中、-30.2% 耗时、-37.5% 真实账单**且磁盘实跑 `pytest` 100% 通过。

---

## 二、面试高频 20 问攻防要点

### Q1. 为什么在原版已有 `ToolOutputBudgetMiddleware` 和 `SummarizationMiddleware` 的情况下，还要做 B1 前缀缓存感知裁剪？
- **要点**：原版 `ToolOutputBudgetMiddleware` 的 `elide_superseded_writes` 因为改写历史消息前缀会导致 KV Cache 失效（上游 `#7319`）默认关闭；而 `SummarizationMiddleware` 是触发上限后全量摘要重写，属于兜底压缩。中间地带如果做朴素逐轮裁剪（每轮把刚滑出窗口的一条旧输出截短），会导致**每轮都在重建最近保留窗口的 KV Cache**。
- **实测证据**：离线 DeepSeek 10:1 缓存价差下，朴素逐轮裁剪虽然把输入 Token 压低了 59.3%，但触发 100 次 Cache Bust，有效账单反而比什么都不干的 `vanilla_baseline` **贵了 +22.1%**（¥1.538 vs ¥1.260）；而我们的 Epoch 分批裁剪将 Bust 压到 14 次，在总 Token 降 45.6% 的同时让真实账单降了 **−14.4%**（Qwen 价表下 **−27.0%**）。

### Q2. 解释一下你的 Epoch 摊销 ROI 公式，它的失效边界是什么？
- **公式**：$\text{net\_roi} = (H+1)\cdot \alpha \cdot \Delta T - (1-\alpha)\cdot S_{\text{after}}$，其中 $\Delta T$ 是本次批量裁剪省下的历史 Token，$S_{\text{after}}$ 是最早修改点之后的剩余后缀 Token（一次性重建惩罚的上界），$\alpha$ 是缓存命中单价与未命中单价之比，$H$ 是预期后续复用轮数。
- **诚实边界（极大加分点）**：在 DeepSeek 10:1 价差（$\alpha = 0.1$）下，缓存命中的边际成本只有重建惩罚的 1/9，所以**当剩余对话轮数不足约 10 轮时，裁剪在数学上必然回不了本**。我们的 12-16 轮短轨迹实测验证了这一边界（当时 epoch 臂比 vanilla 略高 1.5%），而在 32-40 轮长程任务上立即转正并大幅省钱（−14.4%）。短窗口下 ROI 门控拒绝裁剪本身就是正确行为。

### Q3. 你在千问 `qwen-plus` 真实 API 上测到了什么反直觉现象？怎么转化为架构改进的？
- **现象**：在 10 轮真实 `qwen-plus` 消融中，`cache_aware_epoch` 较 `vanilla` 降费 **−27.8%**，且 Epoch 压缩后第 8、9 轮实测命中率高达 **99.2% / 98.9%**；但我们也诚实观察到，即便是字节 100% 不变的 `vanilla_baseline`，在千问隐式缓存模式下第 2-6 轮仍出现 0 命中（整体命中率 33.9%），且在最新 `repo_audit_e2e --mode live` 中 `TokenUsageMiddleware` 再次现场捕获 3 次 `provider_replica_miss`（`hit_rate` 从 `64.6%` 骤降至 `0.0%`/`10.7%`，但 `diverged_idx=None`），原因是云端推理集群多副本负载均衡导致的非粘性冷启动。
- **架构演进**：我们由此推导出**有效折扣模型** $\alpha_{\text{eff}} = 1 - p_{\text{hit}}(1 - \alpha)$，并在 `CacheAwareOptions` 中落地了 `adaptive_stickiness=True`（跳过第 1 轮冷启动，滑动观测最近暖轮的实际命中率 $p_{\text{hit}}$）：对 DeepSeek/Anthropic/显式断点等高粘性供应商自动拉长周期护前缀，对多副本非粘性供应商自动放宽裁剪门槛。同时在 `TokenUsageMiddleware` 里加入前缀指纹 Diff，能明确区分 `"tool_transform:..."`（代码 Bug）和 `"provider_replica_miss"`（云端副本抖动）。

### Q4. 上游 Bug #1（Turn-2 系统消息缓存击穿）是怎么发现的？修复有什么边界？
- **发现路径**：跑 V0 基线时发现 `vanilla_baseline` 什么裁剪也没开却出现了 4 次 Cache Bust（每条轨迹都在 Turn 2 必爆）。排查 `first_diverged_index == 0` 定位到 `ToolErrorHandlingMiddleware._model_request` 只有在出现首条 `ToolMessage`（Turn 2）后才把 `_TOOL_RESULT_CONTRACT` 追加进 `SystemMessage`。
- **修复边界**：改为 `needs_contract = messages_changed or bool(getattr(request, "tools", None))`。只要绑定了工具就在 Turn 1 注入静态契约，保证 Turn 1 与 Turn 2+ 系统前缀完全字节一致；而纯聊天无工具场景不注入，零额外 Token；同时保留 `_TOOL_RESULT_CONTRACT_KEY` 幂等防重入。

### Q5. 为什么 B1 要做成独立扩展包（`deerflow-extension-cache-aware-context`），而不是直接写死进 `deerflow-harness`？
- DeerFlow 的 `AGENTS.md` 明确规定了 **Extension-First 原则**：实验性或策略型上下文治理能力不得耦合宿主内部模块，必须通过 `deerflow-extension-api` 契约注册。
- 我们在实现中做到了**零 `deerflow.*` 内部导入**：通过 `deerflow_extension_api.append_tool_transform` 写入标准 `deerflow_tool_transforms`（含 `source_sha256`），保证宿主的 `LoopDetectionMiddleware` 和回执观察者能穿透占位符识别原始结果；同时补齐 `pyproject.toml` 的 `dev` 依赖并通过了 `test_extension_package_ci.py` 与 GitHub Actions 上 `scripts/check_extension.py` 的真实 wheel 构建隔离验证。

### Q6. `TokenUsageMiddleware` 的前缀指纹 Diff 会不会拖慢热路径或违反 `blocking_io` 门禁？
- 不会。前缀 Diff 全程纯内存计算：对每条消息做确定性 JSON 规范化 + SHA-256 截断 16 位 hex，复杂度 $O(N)$，通常耗时 < 0.2ms；历史前缀缓存使用 `threading.Lock` 保护的有界 LRU（`max_tracked_runs=100`），与 `LoopDetectionMiddleware` 保持一致的 `(thread_id, run_id)` 隔离与 `reset(thread_id)` 生命周期，零文件/网络 I/O。

### Q7. B2 `LoopDetectionMiddleware` 升级时，如何平衡“高召回拦截停滞”与“0 误报不打断正常多步工作”？
- 核心是**区分“有状态推进的重复工具调用”与“无状态推进的停滞”**：
  1. **写边界错误类区分**：未发生文件写入前，相同调用反复报错折叠为 `"error"`（防止递增重试号伪装成进展）；发生 `write_file`/`str_replace` 之后，提取具体异常类（`ImportError` -> `AssertionError`）避免误杀正常迭代修复。
  2. **乒乓循环（Layer 1.5a）**：强制要求周期 $k \in \{2,3\}$ 内包含**多工具交替**且**至少一个重复报错步骤**，不干扰纯成功的轮询或工作流。
  3. **参数抖动与同错停滞（Layer 1.5b/c）**：显式将 `read_file` 排除在 `_JITTER_TRACKED_TOOLS` 之外（保护顺序翻页读取），且同错停滞计数在遇到**任意文件写入或同工具成功执行**时立即归零。

### Q8. 真实 `qwen-plus` 实测中 B2 暴露了什么离线测试没覆盖的盲区？
- 离线合成用例只模拟了微调 `pytest` 参数（`-q`, `-v`, `-s`），Jaccard 相似度很高（> 0.6）。但真实 `qwen-plus` 面对缺失 SDK 陷阱时，连续尝试了 `pytest`, `pip list`, `ls -la`, `env`, `python -c ...` 等语义完全发散的命令，Jaccard 降到 `0.0`，绕过了原有抖动检测——尽管每次都命中同一个 `ModuleNotFoundError`。
- 此外 `ToolErrorHandlingMiddleware` 外层包了一层 `RuntimeError`，导致原 `_extract_error_signature` 对 `HTTP 403` 返回了泛化的 `RuntimeError`。修复后新增 Layer 1.5c 同工具连续具体错误签名检测，真实 `qwen-plus` 立即在 5 次工具调用内精准警告并熔断（费用降 **−70.9%**）。

### Q9. B3 `ToolResultCacheMiddleware` 在中间件链里放在哪里？为什么顺序不能乱？
- 放在 `_build_runtime_middlewares` 的共享尾部（Lead 与 Subagent 共享同一线程键存储），**位于 `ToolReceiptMiddleware` / `GuardrailMiddleware` / `ReadBeforeWriteMiddleware` 之内，`ToolErrorHandlingMiddleware` 之外**。
- 原因：
  1. 在 authz/guardrails 之后 -> 被拒绝的敏感调用永远不会命中缓存绕过权限校验；
  2. 在 `ToolReceiptMiddleware` 之内 -> 缓存命中的 `ToolMessage` 依然能被外层盖章生成合法回执，不破坏账本校验；
  3. 在 `ToolErrorHandlingMiddleware` 之外 -> 异常和错误元信息已被内层统一标准化，缓存层只缓存 `status == "success"` 且非 `partial_success` 的干净结果。

### Q10. 讲一下真实 LLM 实测中 B3 暴露的并发读写竞态 Bug 及修复方案。
- **现场复现**：在真实 `qwen-plus` 测试中，模型在单条 `AIMessage` 里并行发出了 `[str_replace("cache_cfg.py"), read_file("cache_cfg.py")]`。LangGraph `ToolNode` 在线程池里并发执行这两个工具；原实现仅在写工具 `finally:` 失效缓存，内存缓存命中只需 ~5µs，远快于磁盘写 I/O（~500µs），导致并发 `read_file` 抢先返回了旧值 v1！
- **修复**：引入**写前+写后双重失效 + 在途写屏障（in-flight write barrier）**：写工具进入 `handler` 前先通过 `begin_file_write` / `begin_workspace_write` 立即淘汰缓存、递增代际并标记在途写计数；在途写期间并发读强制穿透且拒绝 `put` 回填（防旧值污染）；写完后在 `finally:` 调用 `end_*_write` 再次失效并释放屏障。并补充了 `threading.Event` 多线程屏障回归测试验证。

### Q11. `bash` 工具为什么采用保守的整工作区失效，而不是解析命令里的文件路径？
- Shell 命令可能通过重定向、脚本调用、`git checkout`、构建工具间接修改任意文件，静态正则解析路径极易漏判导致脏读。按“宁可保守失效（多一次本地读），绝不返回脏数据”的原则，任何 `bash` 调用前后都会递增 `workspace_epoch` 使该线程下所有文件与目录扫描（`grep`/`glob`/`ls`）缓存失效，同时保留互不相关的 `web_search`/`web_fetch` 缓存不受影响。

### Q12. 你的 B3 VCR `record/replay` 钩子是如何做到不破坏异步 `blocking_io` 门禁的？
- 生产默认 `vcr_mode="off"`，完全零磁盘 I/O。
- `record` 模式下，热路径 `wrap_tool_call` / `awrap_tool_call` 仅向受锁保护的内存字典写入深拷贝，绝不在异步协程中写文件，而是由评测脚本在 run 结束后显式调用 `flush_vcr()` 落盘；
- `replay` 模式下，在中间件 `__init__` 初始化阶段一次性加载 JSON 磁带到内存，运行期纯内存查表并盖上 `append_tool_transform(..., "vcr_replay")` 标记。

### Q13. 如果线上面对上万并发线程，`ToolResultCacheStore`、`PromptCacheTelemetryStore` 和 `SubagentFailureBlackboard` 会不会 OOM？
- 三个组件全部采用有界 LRU（`OrderedDict` + `move_to_end` + 超限 `popitem(last=False)`），并配套三重边界（线程数上限、单线程条目上限、单条内容字节上限），**且全部已接入 Gateway `DELETE /api/threads/{thread_id}` 的 `_delete_thread_data_with_reservation()` 清理钩子**（best-effort 同步释放），确保长驻 Gateway 进程既不会无限增长也能在会话删除时立刻归还内存。

### Q14. 你的中间件如何保证变更对线上发布可审计、可追溯？
- 遵守 DeerFlow 的 `release_policy_parameters()` 契约：所有带行为阈值的中间件（`LoopDetectionMiddleware`、`ToolResultCacheMiddleware`、`SubagentBlackboardMiddleware`、`CacheAwareContextMiddleware`）均返回 JSON 安全的确定性参数字典，通过 `canonical_hash()` 校验（纳入 `test_middleware_release_policy.py`）；特别注意 `ToolResultCacheMiddleware` 只暴露 `backend` 类型而**绝不将含密码的 `redis_url` 泄露进发布策略哈希**。

### Q15. 显式 Prompt-Cache 断点（`cache_control: {"type": "ephemeral"}`）如何做到不污染 Checkpoint，你在真机上还踩到了什么反直觉的坑？
- **非侵入式双层解耦设计**：
  1. 扩展层 `CacheAwareContextMiddleware`（opt-in `emit_cache_breakpoints=True`）在 Epoch 压缩完成后，只在稳定边界消息的 `additional_kwargs["deerflow_cache_breakpoint"] = True` 打标，并在下一次 Epoch 自动清理过期断点；
  2. 模型层 `PatchedChatOpenAI._get_request_payload()`（受 `ModelConfig.explicit_cache_breakpoints` 开关控制，不支持该字段的模型类由 `models/factory.py` 自动剥离）仅在发往 Provider 的 **payload 副本**上将首条 System 消息与最近打标消息投影为 `cache_control: {"type": "ephemeral"}`（上限 4 个断点），内存消息对象与 LangGraph Checkpoint 保持纯文本原样，完全避免跨模型回放不兼容。
- **真机 DashScope 实测反例（极大加分点）**：我们在真机压测中发现，对只有 ~50 token 的短 System Prompt 开启 `explicit_cache_breakpoints=True` 时，DashScope 切入显式缓存路径（要求前缀 ≥ 1,024 tokens）反而使隐式缓存命中从 `5,824` 骤降至 `2,904` tokens！这从实证层面证明了 `ModelConfig.explicit_cache_breakpoints` **必须默认关闭（opt-in）**，仅针对 Anthropic/Bedrock/OpenRouter 或长前缀（≥ 1,024 tokens）配置开启。

### Q16. 多 Worker Gateway 横向扩容时，`ToolResultCacheMiddleware` 的分布式 Redis 后端如何保证写屏障与版本失效的原子性？
- 抽离 `ToolResultCacheBackend` 协议并实现 `RedisToolResultCacheBackend`（`tool_result_cache_backend.py`），将 `GET`、`PUT`、`BEGIN_FILE_WRITE`、`END_FILE_WRITE`、`BEGIN_WS_WRITE`、`END_WS_WRITE` 全部封装为 **6 段服务端原子 Lua 脚本**，在单个 Redis 事务步内同时校验 `active_ws_writes`、`active_file_writes`、`file_epoch`、`workspace_epoch` 与条目读写，避免多 Worker 间 `GET -> INCR -> SET` 的网络往返竞态。
- **工程健壮性**：
  1. 任何 Redis 连接超时或命令异常统一 **fail-open** 降级直通底层工具，绝不阻断 Agent 执行；
  2. 在异步路径 `awrap_tool_call` 中通过 `asyncio.to_thread` 卸载同步 Redis 客户端调用，满足 `blocking_io` 零阻塞事件循环门禁；
  3. 单元测试通过实现完整 Lua 语义的 `_FakeAtomicRedis` 验证了跨 Worker 命中、在途写屏障防脏读、文件/工作区版本失效与断连 fail-open 降级。

### Q17. 跨 Subagent 失败经验黑板（`SubagentFailureBlackboard`）如何做到“兄弟子 Agent 少踩坑”又不破坏 Prompt KV Cache？
- **痛点**：并行 Subagent 各自独立探测环境（如缺失内部私有 SDK `internal_erp_connector`），传统做法往 `SystemMessage` 注入经验会立刻击穿所有兄弟 Subagent 的第 0 条系统前缀 KV Cache。
- **解法**：
  1. 当 `LoopDetectionConfig.share_stagnation_advisories=True` 时，B2 停滞检测触发后将结构化 `FailureAdvisory` 发布到线程级有界黑板（按 `(tool_name, error_signature)` 去重，对 `bash`/`bash_tool` 合并发散命令避免上下文膨胀）；
  2. `SubagentBlackboardMiddleware` 仅在 `wrap_model_call` / `awrap_model_call` 时，在**请求末尾追加临时 `HumanMessage(name="subagent_advisory")`**（不改写 `SystemMessage`，不写入持久化状态）；
  3. 一旦任意 Subagent 成功执行 `write_file`/`str_replace`，黑板自动失效同工作区旧提示，防止“过时失败提示”误导后续修复。

### Q18. 为什么选择 Extension-First 独立包落地 `deerflow-extension-repo-auditor`？它的 Multi-Agent 编排与防重复机制怎么设计？
- **为什么独立扩展**：严格遵循 DeerFlow 2.0 架构边界——业务域编排不污染 `deerflow-harness` 内核，`examples/deerflow-extension-repo-auditor` 仅依赖 `deerflow-extension-api`（零 `deerflow.*` 导入），并已接入前端 `bundled-documentation.json` 快照与 GitHub Actions `extension-package-isolation` Job（Ubuntu + `uv 0.11.1` 下 27s 完成 wheel 构建、契约校验与独立 `uv venv` 单测）。
- **核心架构**：
  1. **静态拓扑规划（`scanner.py`）**：用 Python `ast` 解析跨模块导入构建 DAG 拓扑分层，自动识别被多模块共享读取的热点文件（如 `core/config.py`，供 B3 缓存最大化命中），并为不同阶段推荐分层模型档位（Explorer 轻模型 / Fixer 强模型），同时严格拦截路径穿越。
  2. **事务型并发看板（`board.py`）**：基于 SQLite WAL 模式持久化缺陷项，通过 `BEGIN IMMEDIATE` 原子认领（`claim_audit_item`）保证多并发 Fixer 不会重复修复同一缺陷；并通过 `user_id + thread_id` 强制租户隔离。
  3. **不可伪造的验证门禁**：`submit_fix_verification` 强制校验 `exit_code == 0` 且 `passed_count > 0 && failed_count == 0`，杜绝模型口头声称“已修好”却未过单测的幻觉；所有 SQLite/AST I/O 均在 `asyncio.to_thread` 中执行。

### Q19. 讲一下三臂 Multi-Agent 端到端消融中，为什么真机首次跑出 B3 命中率 0%，收敛权限后立刻飙升到 44.4%？
- **实测复盘**：在 `repo_audit_e2e.py --mode live` 首次试跑中，我们把 `[read_file, str_replace, bash]` 全量工具交给了并行 Explorer；Qwen 在第一轮直接并行发出 `[read_file("core/config.py"), read_file("billing/calculator.py"), bash("pytest ...")]`。由于 `bash` 属于工作区写工具，B3 的 **fail-closed 写屏障**立刻生效并递增 `workspace_epoch`，把并发读与跨 Subagent 缓存全部清空（命中率 0%）。
- **架构收敛**：按最小权限原则将并行 Explorer 收敛为**严格只读（仅 `read_file`）**，仅把 `str_replace` 与 `bash(pytest)` 授予 Fixer 后：
  - `read_file` 后端执行从 **9 → 5（-44.4%，4 次真实跨 Subagent 命中）**，总工具执行 **12 → 8（-33.3%）**；
  - 结合 `qwen-plus`（Fixer）+ `qwen-flash`（并行只读 Explorers）分级路由，端到端延迟从 **38.49s → 26.87s（-30.2%）**，真实账单从 **¥0.007178 → ¥0.004484（-37.5%）**，磁盘实跑 `pytest` 100% PASS、0 Fixer 误杀、0 脏读。
- **面试价值**：这个案例直接证明了“**Multi-Agent 能力最小权限隔离不仅是安全边界，更是工具缓存与并发性能的决定性前提**”。

### Q20. 长驻 Gateway 进程下，端到端缓存可观测性与内存生命周期闭环是如何落地的？
- **全链路打通**：
  1. `TokenUsageMiddleware.from_shared_store()` 将 Lead Agent 接入进程级有界 `PromptCacheTelemetryStore`；
  2. Gateway `GET /api/threads/{thread_id}/token-usage` 新增 `include_cache_telemetry` 查询参数，通过 `response_model_exclude_unset=True` 向后兼容透出实时 `prompt_cache_economics` 与 `tool_result_cache` 命中统计；
  3. `DeerFlowClient.stream()` 精确归集 `input_token_details.cache_read`（不与 `input_tokens` 重复累加）并在 `end` 事件透出 `cache_read_tokens`；
  4. Gateway `DELETE /api/threads/{thread_id}` 的 `_delete_thread_data_with_reservation()` 以 best-effort 同步调用三处 `reset_shared_*` 清理钩子，彻底闭合内存生命周期。

---

## 三、中英文简历 STAR 模板（可直接复制）

### 中文版
> **DeerFlow 2.0 运行时上下文治理、分布式中间件与 Multi-Agent 代码审计扩展（基于 `bytedance/deer-flow` 二次开发）** | *Python / LangGraph / Redis Lua / SQLite WAL / Qwen / DeepSeek*
> - **KV 前缀缓存治理与全链路遥测闭环**：定位并修复 `ToolErrorHandlingMiddleware` 第 2 轮改写系统消息导致的 KV 缓存必发击穿（击穿 `4 -> 0`，单链降本 3.2%，通过 1,957 项关联上游测试零回归）；遵循 Extension-First 独立实现零宿主依赖的 Epoch 摊销裁剪与自适应 $p_{\text{hit}}$ 扩展，并落地 `PatchedChatOpenAI` 非侵入式显式 `cache_control` 断点投影、共享 `PromptCacheTelemetryStore`、Gateway 删线程内存回收与实时缓存账单接口；离线长程基准降费 **−14.4%（DeepSeek）/ −27.0%（Qwen）**（较逐轮裁剪 **−29.9%**、Token **−45.6%**），真机 `qwen-plus` 10 轮实测降费 **−27.8%**、压缩后命中率达 **99.2%**。
> - **多层停滞熔断、跨 Subagent 黑板与分布式并发工具缓存**：升级 `LoopDetectionMiddleware` 支持写边界异常进度、多工具乒乓循环与发散命令同错停滞（离线召回 **66.7% -> 100%**、误报 **25% -> 0%**；真机停滞任务费用 **−70.9%**、耗时 **−64.0%**），并新增线程级 `SubagentFailureBlackboard` 通过尾部临时 `HumanMessage` 共享停滞经验（零 `SystemMessage` 漂移）；新增 `ToolResultCacheMiddleware` 写前+写后在途写屏障（修复实测并行 `[str_replace, read_file]` 脏读竞态）、同步/异步 Singleflight 合并、零热路径 I/O VCR 及 6 段原子 Lua 脚本 `RedisToolResultCacheBackend`（fail-open + `asyncio.to_thread`）。
> - **Extension-First Multi-Agent 标杆落地与三臂真机消融**：独立研发零 `deerflow.*` 导入的 `deerflow-extension-repo-auditor` 扩展包（Python AST 依赖 DAG 拓扑规划 + SQLite WAL `BEGIN IMMEDIATE` 原子认领 + `exit_code == 0` 测试门禁），通过 GitHub Actions Ubuntu + `uv` 隔离 wheel 构建与 740 项回归测试全绿；在三臂真机 DashScope 消融（`qwen-plus` Fixer + `qwen-flash` 只读 Explorers）中实现 **44.4% B3 跨子 Agent 读缓存命中**、端到端耗时 **−30.2%**、真实账单 **−37.5%** 且 100% 磁盘实测 `pytest` 通过。

### English Version
> **DeerFlow 2.0 Runtime Context Governance, Distributed Middleware Suite & Multi-Agent Repo Auditor (Fork of `bytedance/deer-flow`)** | *Python, LangGraph, Redis Lua, SQLite WAL, Qwen/DeepSeek*
> - **KV Prompt-Cache Governance & End-to-End Telemetry**: Diagnosed and fixed a Turn-2 `SystemMessage` mutation in `ToolErrorHandlingMiddleware` (`4 -> 0` cache busts, 0 regressions across 1,957 upstream tests); built a zero-host-dependency `deerflow-extension-api` plugin for ROI-amortized epoch compaction with adaptive $p_{\text{hit}}$, non-invasive `PatchedChatOpenAI` opt-in `cache_control` breakpoint projection, shared `PromptCacheTelemetryStore`, Gateway `DELETE /threads/{id}` memory reclamation + live `token-usage` cache telemetry, and `DeerFlowClient` `cache_read_tokens` accounting (**−14.4% DeepSeek / −27.0% Qwen** offline cost vs vanilla, **−27.8%** live `qwen-plus` cost with **99.2%** post-epoch hit rate).
> - **Stagnation Interception, Cross-Subagent Blackboard & Distributed Tool Cache**: Upgraded `LoopDetectionMiddleware` with edit-boundary progress awareness, period-$k$ ping-pong detection, and divergent-command identical-error stagnation (**100%** recall / **0%** FP offline; **−70.9%** cost & **−64.0%** latency on live `qwen-plus` traps) plus a thread-scoped `SubagentFailureBlackboard` injecting request-only trailing `HumanMessage` advisories (zero `SystemMessage` drift); built `ToolResultCacheMiddleware` with a pre+post in-flight write barrier (fixing a live parallel `[str_replace, read_file]` race), sync/async Singleflight coalescing, zero-hot-path-I/O VCR, and an atomic 6-script Lua `RedisToolResultCacheBackend` (fail-open + `asyncio.to_thread`).
> - **Standalone Multi-Agent Vertical Extension & 3-Arm Live Ablation**: Authored `deerflow-extension-repo-auditor` (zero `deerflow.*` imports; Python AST dependency DAG planner + SQLite WAL `BEGIN IMMEDIATE` atomic claiming + `exit_code == 0` test verification gate), validated via green GitHub Actions Ubuntu/`uv` wheel isolation CI and 740 passing regression tests; live DashScope 3-arm ablation (`qwen-plus` Fixer + `qwen-flash` read-only Explorers) achieved **44.4% B3 cross-subagent read hit rate**, **−30.2% latency**, **−37.5% real billed cost**, and **100%** on-disk `pytest` pass rate.
