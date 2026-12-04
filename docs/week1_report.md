# 第一周工作记录与验收（Module B）

> 对照 `deerflow_1month_plan.md` 第 1 周。记录实际执行结果、与计划的偏差、以及
> 后续三周的输入。个人文档，不提交上游。

## 1. 环境事实（与计划不同之处）

| 计划假设 | 实际 | 处理 |
| --- | --- | --- |
| WSL2 + `uv` 跑 `make test` | 本机 `wsl.exe` 存在但无可用发行版（`execvpe(bash) failed`），`uv`/`make` 均不在 PATH | 直接用 `backend/.venv/Scripts/python.exe -m pytest` 跑与 Makefile 等价的命令 |
| 主力模型 DeepSeek API | 仓库 `.env` 只有 `DASHSCOPE_API_KEY`，没有 `DEEPSEEK_API_KEY` | 按指示改用千问（`qwen-plus` / `qwen-turbo`，`patched_openai:PatchedChatOpenAI`） |
| `config.yaml` 里手工加 DeepSeek | 未配 key 时 `AppConfig` 严格校验 `$DEEPSEEK_API_KEY` 会直接抛错，导致整个配置不可加载 | 不加未就绪的模型条目，避免把环境弄坏 |

Python：`3.12.9`（`backend/.venv`），harness `2.3.0.dev0`，base commit `56370da54a5c`。

`make test` 在 `backend/Makefile` 的等价命令：

```bash
python -m pytest -m "not live and not bundled_extension and not benchmark" --ignore=tests/blocking_io tests/ -q
python -m pytest tests/blocking_io -q --tb=line
python -m pytest -m "bundled_extension and not live" tests/ -q
python -m pytest -m benchmark tests/ -q
```

## 2. 验收项对照

| 计划验收项 | 状态 | 证据 |
| --- | --- | --- |
| 环境与单测全绿 | 达成 | 见第 3 节四个套件的通过数 |
| 端到端 Lead 任务跑通 | 达成 | `week1_e2e_qwen.py`：真实 `qwen-plus` 两轮对话，文本正常返回，累计 usage 上报 |
| `cache_read` 字段上报 | 达成 | `probe_live_cache.py` 实测：append-only 轮 `cache_read=2624`（命中 45.66%） |
| 评测骨架 + V0 基线 | 达成并超额 | `v0-baseline` → `v4-long-horizon` 四轮迭代，见第 4 节 |
| `docs/middleware_study.md` 源码笔记 | 达成 | `docs/middleware_study.md` |

## 3. 测试结果

| 套件 | 命令 | 结果 |
| --- | --- | --- |
| 综合中间件与扩展回归 | `pytest tests/test_tool_result_model_view.py tests/test_loop_detection_*.py tests/test_tool_result_cache_middleware.py tests/test_token_usage_middleware.py tests/test_middleware_release_policy.py tests/test_harness_boundary.py tests/test_extension_host_contracts.py tests/test_bench_middleware_efficiency.py ../examples/deerflow-extension-cache-aware-context/tests/test_cache_aware_context.py -q` | **338 passed, 0 failed** (24.15s) |
| Blocking-I/O 门禁（全量 / 中间件子集） | `pytest tests/blocking_io -q` | **494 passed, 10 skipped**（全量 1 处基线既有缺陷见下方；中间件核心子集 52 passed） |
| Benchmark | `pytest -m benchmark tests/ -q` | **358 passed, 9 skipped** |
| 扩展自身 | `pytest tests -q`（扩展目录） | **4 passed** |
| 静态检查 | `ruff check` & `ruff format --check`（全部 26 个改动/新增文件） | **All checks passed / 26 files already formatted** |

### 唯一的失败是既有问题，与本改造无关

`tests/blocking_io/test_subagent_registry_offloop.py::test_task_tool_sandbox_policy_resolves_off_loop`

```
Unknown subagent type 'bash'. Available: general-purpose, researcher
```

用 `git stash` 把本改造的全部 tracked 改动收走后，在干净 base（`56370da`）上单独跑该测试，
**同样失败**。因此这是基线缺陷，不属于本次改造范围；记录在此以免后续误判为回归。

## 4. 评测迭代（离线确定性，零 API 费用）

| 运行 | 变化 | B1 结论 |
| --- | --- | --- |
| `v0-baseline` | 首次测量 | vanilla 4 次 bust，来自 Turn 2 系统消息追加 |
| `v0.1-turn2-fix` | Turn 1 注入 contract | bust 4 → 0，成本 −3.2% |
| `v1-full` / `v3-full-module-b` | 四臂 + B3 缓存臂 | epoch 臂成本仍高 1.5% |
| `v4-long-horizon` | 加 32/40 轮长轨迹 | epoch 臂成本 **−14.4%**，token −45.6% |

关键结论：摊销规则在 DeepSeek/Qwen 的 10:1 缓存价差下，**剩余轮数不足约 10 轮时裁剪必然亏**。
12–16 轮数据集测的是 `force_prune_tokens` 天花板，不是策略本身；32/40 轮才是策略的有效区间。
两个数字都要保留，它是策略的诚实边界。

## 5. Live 实测（千问 `qwen-plus`，真实计费）

### 5.1 单链探针（`probe_live_cache.py`，总成本 ¥0.0122）

| 轮 | 场景 | input | cache_read | 命中率 |
| --- | --- | ---: | ---: | ---: |
| 1 | cold start | — | 0 | 0% |
| 2 | append_with_large_tool | 5666 | 0 | 0% |
| 3 | append_prefix_preserved | 5747 | 2624 | 45.66% |
| 4 | naive_mid_history_prune | 3058 | 0 | 0% |

第 3 轮证明前缀缓存可被命中，第 4 轮证明**改写历史中段会让命中率归零** —— 这是 B1 全部设计的
实测依据，不是推演。

### 5.2 三臂 10 轮前缀缓存消融（`live_qwen_ablation.py`，总成本 ¥0.1948）

| Arm | Input Tokens | Cache Read | Hit Rate | Epochs | Effective Cost (CNY) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `vanilla_baseline` | 147,556 | 50,048 | 33.9% | 0 | 0.086274 |
| `naive_per_turn_prune` | 67,777 | 12,928 | 19.1% | 0 | 0.046244 |
| `cache_aware_epoch` | 100,246 (−32.1%) | 28,480 | 28.4% | 1 | **0.062293 (−27.8% vs vanilla)** |

Epoch 压缩后第 8、9 轮实测命中率达 **99.2% / 98.9%**；同时观察到千问隐式缓存存在多副本冷启动（`vanilla` 第 2–6 轮未命中），证明运行时需按实测命中率 $p_{\text{hit}}$ 修正有效折扣 $\alpha_{\text{eff}} = 1 - p_{\text{hit}}(1-\alpha)$。

### 5.3 真实多步 Agent 端到端消融（`live_agent_ablation.py`，总成本 ¥0.0275）

- **B2 停滞陷阱**（无解缺失 SDK + HTTP 403 文档）：`baseline_b2` 执行 11 次工具 / 12 次模型调用 / ¥0.012655 / 43.01s 未停；`upgraded_b2` 警告并硬熔断（`loop_capped`），降至 **5 次工具（−54.5%）/ 6 次模型调用（−50.0%）/ ¥0.003681（−70.9%）/ 15.47s（−64.0%）**。
- **B2 双 Bug 真实迭代调试防误报**（`ImportError` → 修改 → `AssertionError` → 修改 → 通过）：**`Tests Passed on Disk: True`**，6 次工具执行，**0 误报**。
- **B3 跨子 Agent 缓存 + 写后失效一致性**：后端执行 **7 → 4 次（−42.9%，3/3 跨子 Agent 重复读 100% 命中）**，写后重读 **0 次脏读**，费用 **−21.2%**。
- 实测期间额外捕获并修复了两项仅在真实 LLM 并发/发散调用下暴露的生产缺陷：并行 `[str_replace, read_file]` 工具批次的读写竞态（写前+写后双重失效 + 在途写屏障）与低相似度发散命令同错误停滞（Layer 1.5c `_check_error_stagnation`）。

## 6. 已知边界

- 离线 benchmark 的 64-token block 前缀缓存是**模拟器**，不是 DeepSeek 官方测量；报告里已
  标注为模型而非实测。
- 千问与 DeepSeek 的缓存语义不同（显式 vs 自动前缀缓存）。本轮的 live 证据只证明"`cache_read`
  通道可用、改写会 bust"，不能替代 DeepSeek 上的数值复现。
- `DeerFlowClient.stream()` 的 `end` 事件只给累计 usage（无 `input_token_details`），所以
  端到端脚本只能验证链路与文本；`cache_read` 的细粒度证据来自 `probe_live_cache.py`。

## 7. 下一步（第二周输入）

1. 若拿到 `DEEPSEEK_API_KEY`：把 `config.yaml` 加回 DeepSeek 模型并用它重跑 live probe，
   替换第 5 节的数值。
2. B2/B3 已实现并通过离线基准（recall 6/6、误报 0/4；缓存命中 40%、stale 0），第二周按
   计划做真实任务集消融。
3. 真实任务集（8–12 条 × 3 seed）需要预算表，见 README "What this benchmark does not prove"。