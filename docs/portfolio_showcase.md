# DeerFlow 2.0 Runtime Context Governance & Reliability Middleware Suite (Module B)

> Deep systems upgrades to [`bytedance/deer-flow`](https://github.com/bytedance/deer-flow) (base `56370da54a5c`, harness `2.3.0.dev0`) addressing prompt-cache economics, multi-turn stagnation recovery, and concurrent cross-subagent tool caching — validated across deterministic offline benchmarks and live DashScope `qwen-plus` multi-step agent runs.

---

## Architecture Overview

```mermaid
flowchart TD
    USER["User / Multi-Step Agent Run"] --> CHAIN["DeerFlow Middleware Chain (Lead + Subagent)"]
    CHAIN --> ERR["Turn-1 Static Contract Fix (ToolErrorHandlingMiddleware)"]
    CHAIN --> B1["Module B1: CacheAwareContextMiddleware (Extension-First)"]
    CHAIN --> OBS["TokenUsageMiddleware (Prefix-Fingerprint Diff + Bust Attribution)"]
    CHAIN --> B2["Module B2: LoopDetectionMiddleware v2 (Edit-Boundary + Ping-Pong + Error Stagnation)"]
    CHAIN --> B3["Module B3: ToolResultCacheMiddleware (Thread-Scoped + Pre/Post Write Barrier + VCR)"]

    B1 -->|"Epoch-batched ROI pruning + adaptive p_hit"| LLM["LLM Provider (Qwen / DeepSeek)"]
    OBS -->|"Distinguishes tool_transform vs provider_replica_miss"| LLM
    B3 -->|"Deduplicates read-only calls, blocks parallel write/read races"| TOOLS["Sandbox FS & Web Tools"]
    B2 -->|"Structured recovery hints + loop_capped hard stop"| CHAIN
```

---

## Key Upgrades & Real Bugs Fixed

| Component | Problem Found in Upstream / Live Runs | Engineering Solution |
| --- | --- | --- |
| **Upstream Bug #1** (`ToolErrorHandlingMiddleware`) | Appending `_TOOL_RESULT_CONTRACT` lazily on Turn 2 mutated `SystemMessage` at index `0`, busting the Turn-1 KV prefix cache on every tool-using run. | Inject contract on Turn 1 whenever `bool(request.tools)` is true; pure-chat runs stay untouched (`4 -> 0` busts, `-3.2%` cost; 0 regressions across 1,957 related upstream tests). |
| **Module B1** (`deerflow-extension-cache-aware-context` + `TokenUsageMiddleware`) | Per-turn historical pruning destroys KV prefix cache (`+22.1%` billed cost despite `-59%` tokens under 10:1 cache discount); telemetry lacked root-cause bust attribution. | Standalone `deerflow-extension-api` plugin using ROI-amortized epoch compaction + adaptive runtime $p_{\text{hit}}$ ($\alpha_{\text{eff}} = 1 - p_{\text{hit}}(1-\alpha)$) + `append_tool_transform` trail + live per-thread `status` telemetry; O(N) in-memory prefix-diffing & live economics ledger (`get_prompt_cache_summary`) in `TokenUsageMiddleware` separating `tool_transform:*` from `provider_replica_miss`. |
| **Module B2** (`LoopDetectionMiddleware` v2) | Exact call-hash missed period-$k$ ping-pong loops and divergent commands hitting identical errors; collapsing all errors caused false positives on iterative bug fixes. | Edit-boundary concrete error signatures (`ImportError` -> `AssertionError` = progress), multi-tool error-bearing ping-pong detection, and Layer 1.5c consecutive identical-error stagnation resetting after any file edit or success. |
| **Module B3** (`ToolResultCacheMiddleware`) | Lead + parallel subagents repeated identical read/search calls; live `qwen-plus` exposed a real parallel `[str_replace, read_file]` race where RAM cache beat disk write I/O. | Opt-in thread-scoped shared cache with URL/query/path normalization, TTL, conservative `bash` workspace invalidation, **pre+post double-invalidation + in-flight write barrier**, sync/async **Singleflight coalescing** (per-`(thread_id, key)` `threading.Event` / event-loop `asyncio.Future` with write-barrier abort & error isolation), and zero-I/O-hot-path VCR `record/replay` hook. |

---

## Quantitative Results

### 1. Offline Long-Horizon Benchmarks (6 B1 Trajectories 12-40 Turns, 10 B2 Cases, 6 B3 Cases)

![B1 Prompt-Cache Economics](../backend/scripts/benchmark/middleware_efficiency/results/charts/b1_cost_and_hit_rate.svg)

![B2 and B3 Efficiency](../backend/scripts/benchmark/middleware_efficiency/results/charts/b2_b3_efficiency.svg)

| Suite / Metric | V0 Baseline | Naive Per-Turn Prune | Module B Upgraded | Delta |
| --- | ---: | ---: | ---: | --- |
| **B1 Effective Cost (DeepSeek 2.0/0.2)** | ¥1.259798 | ¥1.538295 (+22.1%) | **¥1.079025** | **-14.4% vs vanilla / -29.9% vs naive** |
| **B1 Effective Cost (Qwen 0.8/0.16)** | ¥0.792800 | ¥0.696096 (-12.2%) | **¥0.578493** | **-27.0% vs vanilla / -16.9% vs naive** |
| **B1 Total Input Tokens / Busts** | 3,710,994 / 0 | 1,509,035 / 100 | **2,018,060 / 14** | **-45.6% tokens / -86% busts vs naive** |
| **B2 Stagnation Recall / FP Rate** | 66.7% (4/6) / 25.0% (1/4) | - | **100.0% (6/6) / 0.0% (0/4)** | **+33.3pt recall, 0 FP, -31.7% wasted execs** |
| **B3 Tool Cache Hit Rate / Stale Reads** | 0.0% (0/30) / 0 | - | **40.0% (12/30, 100% redundant) / 0** | **100% stale-read safety** |

### 2. Live DashScope `qwen-plus` Validation (Real API Calls & Real Billed Usage)

![Live qwen-plus End-to-End Validation](../backend/scripts/benchmark/middleware_efficiency/results/charts/live_qwen_end_to_end.svg)

From `results/live-suite-v2.json` (total API spend **¥0.1074 CNY** across 8 multi-step tasks) and `results/live-qwen-ablation.json` (total **¥0.1948 CNY**):

| Live Task (`qwen-plus`) | Baseline | Module B Upgraded | Measured Improvement |
| --- | --- | --- | --- |
| **10-Turn B1 Cache Ablation** | 147,556 tok, ¥0.0863 | 100,246 tok, **¥0.0623** (post-epoch hit **99.2% / 98.9%**) | **-27.8% cost, -32.1% tokens** |
| **T1: B1 Real 5-File Codebase Audit (Adaptive $p_{\text{hit}}$)** | 39,991 tok, ¥0.0270 (22.4% hit) | 29,262 tok, **¥0.0164** (41.6% hit, $p_{\text{hit}}=0.59, \alpha_{\text{eff}}=0.53$) | **-39.4% cost, -26.8% tokens** |
| **T2: Live Prefix-Diff Attribution** | - | `transform_attributed=True`, `provider_replica_miss` separated | **Exact middleware vs cloud miss attribution** |
| **T3: B2 SDK / 403 Stagnation Trap** | 10 execs, ¥0.0093, 26.1s | **5 execs, ¥0.0041, 16.4s** | **-50.0% execs, -56.1% cost, -37.2% latency** |
| **T4: B2 Edit-Test Ping-Pong Trap** | 11 execs, ¥0.0116, 29.8s (hit recursion cap) | **3 execs, ¥0.0023, 11.5s** | **-72.7% execs, -80.1% cost, -61.4% latency** |
| **T5: B2 2-Bug Iterative Debug FP Guard** | - | `passed=True` on disk, `7` execs, **`FP=False`** | **0 false positives** |
| **T6 & T7: B3 Cross-Subagent + Write & Bash Safety** | 7/7 backend, 0 hits | **4/7 backend (42.9% hit), `0` stale reads**, VCR recorded | **-42.9% backend execs, 0 stale reads** |
| **T8: Combined E2E (`B1+B2+B3`)** | 8 backend, ¥0.0077 | **5 backend (2 cache hits), ¥0.0074** | **-37.5% backend execs, -3.8% cost** |

---

## Honest Engineering Boundaries

1. **Short-Horizon Amortization Floor**: Under DeepSeek's 10:1 cache discount ($\alpha = 0.1$), compacting with fewer than ~10 remaining turns cannot repay the one-time prefix rebuild penalty (verified on our 12-16 turn dataset where `cache_aware_epoch` was `+1.5%` vs vanilla, before turning into `-14.4%` on 32-40 turn trajectories).
2. **Implicit vs Sticky Provider Caching**: DashScope's implicit cache exhibits multi-replica cold misses even on append-only prompts (observed `provider_replica_miss` on live `qwen-plus`), motivating our adaptive $\alpha_{\text{eff}} = 1 - p_{\text{hit}}(1-\alpha)$ model.

---

## Quick Reproduction

```bash
# 1. Core CI, extension package CI, contracts, middlewares, and offline benchmark tests
python backend/.venv/Scripts/venv_python.py --chdir-backend -m pytest \
  tests/test_extension_package_ci.py tests/test_extension_api_surface.py \
  tests/test_extension_host_contracts.py tests/test_tool_result_model_view.py \
  tests/test_loop_detection_middleware.py tests/test_loop_detection_result_progress.py \
  tests/test_loop_detection_config.py tests/test_loop_detection_stop_reason.py \
  tests/test_tool_result_cache_middleware.py tests/test_token_usage_middleware.py \
  tests/test_middleware_release_policy.py tests/test_harness_boundary.py \
  tests/test_bench_middleware_efficiency.py \
  ../examples/deerflow-extension-cache-aware-context/tests/test_cache_aware_context.py -q

# 2. Re-run offline long-horizon benchmark & re-render SVG charts (zero API cost)
python backend/.venv/Scripts/venv_python.py --chdir-backend -m scripts.benchmark.middleware_efficiency \
  --label v4-long-horizon --enable-b1-cache-aware --enable-b3-cache --pricing deepseek
python backend/.venv/Scripts/venv_python.py --chdir-backend -m scripts.benchmark.middleware_efficiency.render_charts

# 3. Re-run 8-task live Qwen suite (requires DASHSCOPE_API_KEY in .env, ~¥0.11 total)
python backend/.venv/Scripts/venv_python.py --chdir-backend -m scripts.benchmark.middleware_efficiency.live_suite_v2 \
  --model qwen-plus
```
