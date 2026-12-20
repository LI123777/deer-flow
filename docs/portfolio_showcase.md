# DeerFlow 2.0 Runtime Context Governance, Distributed Middleware Suite & Multi-Agent Repo Auditor

> Deep systems upgrades to [`bytedance/deer-flow`](https://github.com/bytedance/deer-flow) (base `56370da54a5c`, harness `2.3.0.dev0`) addressing prompt-cache economics, multi-turn stagnation recovery, cross-subagent failure sharing, distributed concurrent tool caching, and an Extension-First Multi-Agent repository audit/repair vertical — validated across deterministic offline benchmarks, live DashScope (`qwen-plus` / `qwen-flash`) multi-step runs, and green GitHub Actions CI ([Module B CI](https://github.com/LI123777/deer-flow/actions/workflows/module-b-ci.yml)).

---

## Architecture Overview

```mermaid
flowchart TD
    USER["User / Multi-Agent Audit Run"] --> GW["Gateway API (token-usage & DELETE thread cleanup)"]
    GW --> CHAIN["DeerFlow Middleware Chain (Lead + Subagents)"]
    CHAIN --> ERR["Turn-1 Static Contract Fix (ToolErrorHandlingMiddleware)"]
    CHAIN --> B1["Module B1: CacheAwareContextMiddleware (Extension-First + Explicit Breakpoints)"]
    CHAIN --> OBS["TokenUsageMiddleware (Prefix-Diff + Shared PromptCacheTelemetryStore)"]
    CHAIN --> B2["Module B2: LoopDetectionMiddleware v2 (Edit-Boundary + Ping-Pong + Stagnation)"]
    CHAIN --> BB["SubagentBlackboardMiddleware (Trailing HumanMessage Advisory)"]
    CHAIN --> B3["Module B3: ToolResultCacheMiddleware (Singleflight + Write Barrier + InMemory/Redis Lua + VCR)"]
    CHAIN --> AUDIT["Vertical Showcase: deerflow-extension-repo-auditor (AST DAG + SQLite WAL Board)"]

    B1 -->|"Epoch ROI pruning + PatchedChatOpenAI cache_control projection"| LLM["LLM Provider (Qwen / DeepSeek / OpenAI-Compat)"]
    OBS -->|"Distinguishes tool_transform vs provider_replica_miss + Client cache_read_tokens"| GW
    B2 -. "Publishes stagnation advisories" .-> BB
    B3 -->|"Deduplicates cross-subagent reads, blocks write/read races"| TOOLS["Sandbox FS & Web Tools"]
    AUDIT -->|"Topological shards + atomic claim + pytest exit_code==0 gate"| CHAIN
```

---

## Key Upgrades & Real Bugs Fixed

| Component | Problem Found in Upstream / Live Runs | Engineering Solution |
| --- | --- | --- |
| **Upstream Bug #1** (`ToolErrorHandlingMiddleware`) | Appending `_TOOL_RESULT_CONTRACT` lazily on Turn 2 mutated `SystemMessage` at index `0`, busting the Turn-1 KV prefix cache on every tool-using run (and invalidating Anthropic thinking-block signatures). | Inject contract on Turn 1 whenever `bool(request.tools)` is true; pure-chat runs stay untouched (`4 -> 0` busts, `-3.2%` cost; 0 regressions across 1,957 related upstream tests). Originally submitted as `#8945`; approach subsequently adopted in upstream `bytedance/deer-flow#9171` (`71d6e30ca`: *"The approach follows #8945"*). |
| **Module B1 + Explicit Breakpoints** (`deerflow-extension-cache-aware-context` + `PatchedChatOpenAI`) | Per-turn historical pruning destroys KV prefix cache (`+22.1%` billed cost despite `-59%` tokens under 10:1 cache discount); providers with explicit cache APIs needed non-invasive breakpoint hints. | Standalone `deerflow-extension-api` plugin using ROI-amortized epoch compaction + adaptive runtime $p_{\text{hit}}$ ($\alpha_{\text{eff}} = 1 - p_{\text{hit}}(1-\alpha)$) + `append_tool_transform` trail + opt-in `emit_cache_breakpoints`; opt-in `ModelConfig.explicit_cache_breakpoints` projects `cache_control: {"type": "ephemeral"}` (max 4) onto outgoing `PatchedChatOpenAI` payload copies without mutating messages or checkpoints. |
| **Runtime Lifecycle, Telemetry & Web UI** (`TokenUsageMiddleware` + Gateway + `DeerFlowClient` + `TokenUsageIndicator`) | Long-lived Gateway processes needed live cache economics visibility in both API and Web UI, plus deterministic per-thread memory reclamation; streaming SDK did not surface `cache_read_tokens`. | Extracted bounded process-shared `PromptCacheTelemetryStore`; wired `DELETE /api/threads/{thread_id}` cleanup for prompt-cache store, B3 tool cache, and subagent blackboard; added `GET /api/threads/{thread_id}/token-usage?include_cache_telemetry=true`, `DeerFlowClient.stream()` `cache_read_tokens`, and a React **Cache Efficiency Card** inside `TokenUsageIndicator` (with `rstest` + `tsc --noEmit` CI). |
| **Module B2 + Subagent Blackboard** (`LoopDetectionMiddleware` v2 + `SubagentBlackboardMiddleware`) | Exact call-hash missed period-$k$ ping-pong loops and divergent commands hitting identical errors; sibling subagents repeated unsolvable environment traps independently. | Edit-boundary concrete error signatures (`ImportError` -> `AssertionError` = progress), multi-tool error-bearing ping-pong detection, Layer 1.5c consecutive identical-error stagnation, and opt-in thread-scoped `SubagentFailureBlackboard` (`share_stagnation_advisories`) projecting deduplicated advisories as request-only trailing `HumanMessage(name="subagent_advisory")` (zero `SystemMessage` mutation, auto-invalidated after successful file writes). **Upstream merge:** `bytedance/deer-flow#9375` merged into `main` as `b782c37` (2026-12-20, `2.3.0` milestone, 4 files `+1,208 / -30`, **27 CI checks passed** on final head `6bea005`). Three adversarial review rounds (`willem-bd` -> `eb8d6d0`, `aa311fa`; `ShenAC-SAC` maintainer repros -> `6bea005`) hardened cross-edit unconverged error churn; excluded non-fatal `*Warning` classes and `unknown` exit metadata; canonicalized warn-once keys; added call-hash-free `raw_result_hash` clustering; attributed mixed-batch failures per tool; required target matches for identical non-search outputs; and guarded malformed URLs. |
| **Module B3 + Distributed Redis Backend** (`ToolResultCacheMiddleware` + `tool_result_cache_backend.py`) | Lead + parallel subagents repeated identical read/search calls; live `qwen-plus` exposed a real parallel `[str_replace, read_file]` race; horizontal multi-worker Gateways needed cross-process cache/barrier sharing. | Opt-in thread-scoped shared cache with URL/query/path normalization, TTL, conservative `bash` workspace invalidation, **pre+post double-invalidation + in-flight write barrier**, sync/async **Singleflight coalescing**, pluggable `InMemory` / **atomic Lua `RedisToolResultCacheBackend`** (fail-open, `asyncio.to_thread` async offload, secret-safe `release_policy_parameters()`), and zero-I/O-hot-path VCR `record/replay`. |
| **Vertical Showcase** (`examples/deerflow-extension-repo-auditor`) | Needed an end-to-end Multi-Agent production showcase proving Extension-First isolation plus combined B1/B2/B3 + tiered-model orchestration. | Standalone zero-`deerflow.*`-import `deerflow-extension-api` package with Python AST dependency DAG planner + shared hot-file detection, SQLite WAL transactional board (`BEGIN IMMEDIATE` atomic claiming + `exit_code == 0 && passed_count > 0` verification gate), 5 `ModelTool`s + 2 `BackendAction`s, synced frontend docs snapshot, and Ubuntu `uv` wheel isolation CI (`27s` pass). |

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

### 2. Live DashScope `qwen-plus` Middleware Suite (8 Multi-Step Tasks)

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

### 3. Multi-Agent Repo Audit & Repair 3-Arm E2E Ablation (`repo_audit_e2e.py`)

5-module Python fixture repo (`core/config.py` shared hot file, 2 real bugs in `billing/calculator.py` & `shipping/rates.py`, downstream `checkout/pipeline.py`, unsolvable SDK trap `legacy_sync/adapter.py`) orchestrated with `deerflow-extension-repo-auditor` + full Module B middleware stack:

**Offline deterministic 3-arm ablation (`results/repo-audit-e2e-offline.json`, real middlewares + real on-disk `pytest`):**

| Arm | Model Routing | Backend Execs | B3 Hits (Coalesced) | B2 Trap Stop | Blackboard Shared | B1 Breakpoints | Disk `pytest` | Fixer FP | Simulated Cost | Delta |
| --- | --- | ---: | ---: | :---: | ---: | :---: | :---: | :---: | ---: | --- |
| `vanilla_qwen_plus` | All `qwen-plus` | 20 | 0 (0) | False | 0 | False | **PASS** | False | ¥0.017579 | Baseline |
| `full_stack_qwen_plus` | All `qwen-plus` | 17 | **2 (2)** | **True** | **1** | **True** | **PASS** | False | ¥0.016830 | **-4.3%** |
| `full_stack_tiered` | `qwen-plus` + `qwen-turbo` | 17 | **2 (2)** | **True** | **1** | **True** | **PASS** | False | **¥0.010073** | **-42.7%** |

**Live DashScope 3-arm ablation (`results/repo-audit-e2e-live.json`, real DashScope API + real on-disk `pytest`):**

| Arm | Model Routing | Latency | `read_file` Backend (Total) | B3 Cache Hits | Real Input / Cache / Output Tokens | Disk `pytest` (Board) | Fixer FP | Real Bill (CNY) | Delta |
| --- | --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | --- |
| `vanilla_qwen_plus` | All `qwen-plus` | 38.49s | 9 (12) | 0 (0.0%) | 11,323 / 6,016 / 985 | **PASS (2/2)** | False | ¥0.007178 | Baseline |
| `full_stack_qwen_plus` | All `qwen-plus` | 31.12s (**-19.1%**) | **5 (8)** | **4 (44.4%)** | 10,981 / 4,800 / 747 | **PASS (2/2)** | False | ¥0.007207 | +0.4% |
| `full_stack_tiered` | `qwen-plus` Fixer + `qwen-flash` Explorers | **26.87s (-30.2%)** | **5 (8)** | **4 (44.4%)** | 10,981 / 4,480 / 706 | **PASS (2/2)** | False | **¥0.004484** | **-37.5%** |

### 4. Production-Scale Validation, Long-Prefix Explicit Breakpoints & Real Redis 7 CI Stress

1. **Live DashScope Long-Prefix Explicit Breakpoints (`results/live-explicit-cache-probe.json`, `qwen-plus`, ~3,900-token system prompt, isolated per-arm salt)**:
   - `implicit` (`explicit_cache_breakpoints=False`): **23.8%** overall hit rate (**31.4%** warm-turn T2-T4, suffering multi-replica misses on T2 & T4), real bill **¥0.010842**.
   - `explicit` (`explicit_cache_breakpoints=True`, non-invasive `cache_control: {"type": "ephemeral"}` on system prompt + Turn-2 breakpoint): **74.0%** overall hit rate (**97.7%** warm-turn T2-T4: 96.7% / 98.8% / 97.6%), real bill **¥0.005663 (-47.8%)**, `non_invasive_original_messages_preserved=True`.
2. **Real 857-File Production Repo AST & 16-Thread SQLite WAL Concurrency (`results/repo-scale-bench.json` & Linux CI Run `#49786522482`)**:
   - Scanned the live DeerFlow harness (`backend/packages/harness/deerflow`: **857 real Python files** -> **38 module shards** across **31 topological DAG layers**, **29 shared hot shards**, median scan **`2.67 s`** on Ubuntu CI / `7.15 s` on Windows NTFS).
   - 16 concurrent threads racing to claim 20 findings (**320 attempts**): `exact_one_winner=True`, **`duplicate_claims=0`**, **`sqlite_errors=0`**, P50 **`0.38 ms`** (P95 `9.03 ms` on Ubuntu CI; P50 `1.15 ms` on Windows); verification gate rejected `exit_code=1` and accepted `exit_code=0`.
3. **Real Multi-Process Redis `7.4.12` Lua Stress (`redis_stress_bench.py`, Ubuntu CI Run `#49786522482` against `redis:7-alpine`)**:
   - 3 reader OS processes + 1 writer OS process across 20 file-mutation epochs: **718 reads, `0` stale reads**, P50 **`0.79 ms`**, P95 **`1.59 ms`**, P99 **`2.38 ms`**.
   - 4 OS processes hammering 200 calls over 10 canonical URLs (mixed scheme/host case, query order, slash, fragment): **186 hits (`93.0%`)**, only **`14`** backend executions, P50 **`0.59 ms`**, P95 **`1.49 ms`**.
   - Unreachable-Redis fail-open: `fail_open_ok=True`, **0 interrupted tool calls**.
   - *Real bug caught by live Redis 7 stress*: The very first real-Redis CI run uncovered that synchronous `wrap_tool_call` bypassed `self._store.is_remote_backend` (unlike `awrap_tool_call`) and used `time.monotonic` instead of distributed wall-clock `time.time`; fixed in `685ac84ae` with an atomic 1-RTT `_LUA_CAPTURE_EPOCHS` script and sync remote-backend regression test.

---

## Honest Engineering Boundaries

1. **Short-Horizon Amortization Floor**: Under DeepSeek's 10:1 cache discount ($\alpha = 0.1$), compacting with fewer than ~10 remaining turns cannot repay the one-time prefix rebuild penalty (verified on our 12-16 turn dataset where `cache_aware_epoch` was `+1.5%` vs vanilla, before turning into `-14.4%` on 32-40 turn trajectories).
2. **Implicit vs Sticky Provider Caching**: DashScope's implicit cache exhibits multi-replica cold misses even on append-only prompts (observed 3 live `provider_replica_miss` events with `diverged_idx=None` during `repo_audit_e2e --mode live`, dropping hit rate from `64.6%` to `0.0%`/`10.7%`), motivating our adaptive $\alpha_{\text{eff}} = 1 - p_{\text{hit}}(1-\alpha)$ model.
3. **Explicit `cache_control` Prefix-Length Threshold (Both Sides Verified Live)**:
   - Below DashScope's 1,024-token explicit minimum (~50-token system prompt): explicit `cache_control` dropped `cache_read_tokens` from `5,824` to `2,904`.
   - Above DashScope's threshold (~3,900-token system prompt, realistic agent prompt): explicit `cache_control` raised warm-turn hit rate from **`31.4%` to `97.7%`** and cut real bill by **`-47.8%`**.
   - Consequently, `ModelConfig.explicit_cache_breakpoints` is intentionally **opt-in (`False` by default)** and recommended whenever system prompts + tools exceed 1,024 tokens.
4. **Least-Privilege Role Boundaries Unlock B3 Caching**: Giving read-only Explorers `bash` caused Qwen to batch `read_file` + `bash(pytest)` concurrently, correctly triggering B3's fail-closed workspace write barrier (`0%` hit rate). Scoping Explorers to read-only `[read_file]` and reserving `str_replace` + `bash` for Fixer immediately unlocked **44.4% B3 hit rate** (`9 -> 5` backend reads) with `0` stale reads.
5. **Adversarial Review Edge Cases (`#9375`)**: The three review rounds surfaced cases beyond the initial happy-path suite: sibling failures in a mixed parallel batch must not penalize a succeeding tool (`failed_tools` + per-tool `tool_error_signatures`); identical `"done"` outputs from distinct files or targets are batch work rather than stagnation (normalized target matching for non-`web_search` results); malformed `web_fetch` URLs such as `https://[::1` must yield `None` from feature extraction instead of raising in `after_model`; and built-in bash nonzero exits stamped `error_type="unknown"` must stay on exact-call detection instead of merging unrelated commands under `meta:unknown`. All four were fixed with targeted regressions before merge.

---

## Quick Reproduction & CI Verification

GitHub Actions [`Module B CI`](https://github.com/LI123777/deer-flow/actions/workflows/module-b-ci.yml) runs 4 parallel jobs on every push to `feat/middleware-efficiency` (verified Run `#49786522482` on `685ac84ae`: **Success in 1m 40s**, covering `Module B Suite & Lint`, `Real Redis 7 Multi-Process Lua & Repo Scale Stress`, `Frontend Cache UI Typecheck & Tests`, and `Standalone Extension Wheel & Isolation Check`).

```bash
# 1. Unified Phase 1-5 regression, extension contracts, static blocking_io, and offline benchmark tests (740 passed)
cd backend
PYTHONPATH=".:../examples/deerflow-extension-cache-aware-context:../examples/deerflow-extension-repo-auditor" \
  pytest -q tests/test_tool_result_model_view.py tests/test_patched_openai.py tests/test_model_factory.py \
  tests/test_loop_detection_middleware.py tests/test_loop_detection_config.py tests/test_loop_detection_result_progress.py \
  tests/test_tool_result_cache_middleware.py tests/test_token_usage_middleware.py tests/test_thread_token_usage.py \
  tests/test_client_stream_usage.py tests/test_gateway_runtime_cleanup.py tests/test_extension_host_contracts.py \
  tests/test_extension_documentation.py tests/test_extension_package_ci.py tests/test_extension_api_surface.py \
  tests/test_middleware_release_policy.py tests/test_ci_uv_version_pin.py tests/test_typesafe_config.py \
  tests/test_detect_blocking_io_static.py tests/test_harness_boundary.py tests/test_bench_middleware_efficiency.py \
  ../examples/deerflow-extension-cache-aware-context/tests/test_cache_aware_context.py \
  ../examples/deerflow-extension-repo-auditor/tests/test_repo_auditor.py

# 2. Re-run deterministic 3-arm Multi-Agent Repo Audit ablation (zero API cost)
PYTHONPATH=".:../examples/deerflow-extension-cache-aware-context:../examples/deerflow-extension-repo-auditor" \
  python -m scripts.benchmark.middleware_efficiency.repo_audit_e2e --mode offline

# 3. Re-run live DashScope 3-arm Multi-Agent Repo Audit ablation (requires DASHSCOPE_API_KEY in .env, ~¥0.02)
PYTHONPATH=".:../examples/deerflow-extension-cache-aware-context:../examples/deerflow-extension-repo-auditor" \
  python -m scripts.benchmark.middleware_efficiency.repo_audit_e2e --mode live --lead-model qwen-plus --explorer-model qwen-flash
```
