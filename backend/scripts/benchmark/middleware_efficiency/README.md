# Module B — Middleware Efficiency Benchmark

Offline deterministic benchmark and live cache-economics probe for the
DeerFlow runtime middleware layer
(`backend/packages/harness/deerflow/agents/middlewares/`).

All offline fixtures in `scenarios.py` are explicitly labeled synthetic cases
pinned by `DATASET_VERSION` and `dataset_sha256()`. They execute real DeerFlow
middlewares inside LangChain `create_agent` graphs with zero network access and
zero provider credentials.

## Commands

Run from `backend/`:

```bash
# Offline deterministic benchmark, all three suites, our B1 arm and B3 cache enabled
python .venv/Scripts/venv_python.py --chdir-backend -m scripts.benchmark.middleware_efficiency \
  --label v4-long-horizon --enable-b1-cache-aware --enable-b3-cache \
  --output-json scripts/benchmark/middleware_efficiency/results/v4-long-horizon.json \
  --output-md scripts/benchmark/middleware_efficiency/results/v4-long-horizon.md

# Offline benchmark regression tests (benchmark marker: excluded from core shards)
python .venv/Scripts/venv_python.py --chdir-backend -m pytest -m benchmark tests/test_bench_middleware_efficiency.py -q

# Live cache_read + cache-bust probe (requires DASHSCOPE_API_KEY in repo .env)
python .venv/Scripts/venv_python.py --chdir-backend -m scripts.benchmark.middleware_efficiency.probe_live_cache --model qwen-plus

# Live Qwen 3-arm multi-turn prompt-cache ablation (requires DASHSCOPE_API_KEY)
python .venv/Scripts/venv_python.py --chdir-backend -m scripts.benchmark.middleware_efficiency.live_qwen_ablation \
  --model qwen-plus --turns 10 \
  --output scripts/benchmark/middleware_efficiency/results/live-qwen-ablation.json

# Live real-agent multi-step ablation for B2 & B3 (requires DASHSCOPE_API_KEY)
python .venv/Scripts/venv_python.py --chdir-backend -m scripts.benchmark.middleware_efficiency.live_agent_ablation \
  --model qwen-plus \
  --output-json scripts/benchmark/middleware_efficiency/results/live-agent-ablation.json \
  --output-md scripts/benchmark/middleware_efficiency/results/live-agent-ablation.md

# 8-task live suite v2 covering B1 adaptive p_hit, Track 2 prefix attribution, B2, B3 + VCR, and combined E2E
python .venv/Scripts/venv_python.py --chdir-backend -m scripts.benchmark.middleware_efficiency.live_suite_v2 \
  --model qwen-plus \
  --output-json scripts/benchmark/middleware_efficiency/results/live-suite-v2.json \
  --output-md scripts/benchmark/middleware_efficiency/results/live-suite-v2.md

# Re-render zero-dependency SVG charts under results/charts/
python .venv/Scripts/venv_python.py --chdir-backend -m scripts.benchmark.middleware_efficiency.render_charts

# 3-arm Multi-Agent Repo Audit & Repair E2E ablation (offline deterministic, zero API cost)
PYTHONPATH=".:../examples/deerflow-extension-cache-aware-context:../examples/deerflow-extension-repo-auditor" \
  python -m scripts.benchmark.middleware_efficiency.repo_audit_e2e --mode offline \
  --output-json scripts/benchmark/middleware_efficiency/results/repo-audit-e2e-offline.json \
  --output-md scripts/benchmark/middleware_efficiency/results/repo-audit-e2e-offline.md

# 3-arm Multi-Agent Repo Audit & Repair E2E ablation (live DashScope API, ~¥0.02 total)
PYTHONPATH=".:../examples/deerflow-extension-cache-aware-context:../examples/deerflow-extension-repo-auditor" \
  python -m scripts.benchmark.middleware_efficiency.repo_audit_e2e --mode live \
  --lead-model qwen-plus --explorer-model qwen-flash --arm-pause-seconds 5 \
  --output-json scripts/benchmark/middleware_efficiency/results/repo-audit-e2e-live.json \
  --output-md scripts/benchmark/middleware_efficiency/results/repo-audit-e2e-live.md

# Real 857-file production AST DAG + 16-thread SQLite WAL concurrency stress
PYTHONPATH=".:../examples/deerflow-extension-repo-auditor" \
  python -m scripts.benchmark.middleware_efficiency.repo_scale_bench \
  --output-json scripts/benchmark/middleware_efficiency/results/repo-scale-bench.json \
  --output-md scripts/benchmark/middleware_efficiency/results/repo-scale-bench.md

# Live DashScope long-prefix (>= 2,000 tokens) explicit vs implicit cache_control probe (~¥0.017)
python -m scripts.benchmark.middleware_efficiency.live_explicit_cache_probe --model qwen-plus \
  --output-json scripts/benchmark/middleware_efficiency/results/live-explicit-cache-probe.json \
  --output-md scripts/benchmark/middleware_efficiency/results/live-explicit-cache-probe.md

# Multi-process Redis 7 atomic Lua stress test (pass --redis-url against live Redis 7, or omit for in-process smoke)
python -m scripts.benchmark.middleware_efficiency.redis_stress_bench \
  --redis-url redis://127.0.0.1:6379/0 --epochs 20
```

`--enable-b1-cache-aware` adds the `cache_aware_epoch` arm from
`examples/deerflow-extension-cache-aware-context`; `--enable-b3-cache` mounts
`ToolResultCacheMiddleware` for Suite B3. Without the flags the benchmark
measures vanilla DeerFlow only, which is the baseline every arm is compared
against.

## Latest recorded run — `v4-long-horizon`

Dataset `middleware-efficiency-synthetic-v1` (`sha256:9b8503d0ab33`), 6 B1
trajectories (12–40 turns), 10 B2 cases, 6 B3 cases. Offline simulator pricing:
DeepSeek CNY 2.0 miss / 0.2 hit / 3.0 out per 1M tokens.

### B1 — Prompt-cache economics

DeepSeek CNY pricing (`2.0` miss / `0.2` hit / `3.0` out per 1M, `v4-long-horizon.json`):

| Arm | Total input tokens | Cache read tokens | Cache hit rate | Cache busts | Effective cost (CNY) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `vanilla_baseline` | 3,710,994 | 3,450,240 | 93.0% | 0 | 1.259798 |
| `elide_superseded_writes` | 3,567,346 | 3,222,976 | 90.3% | 8 | 1.381579 (+9.7%) |
| `naive_per_turn_prune` | 1,509,035 | 848,896 | 56.2% | 100 | 1.538295 (+22.1%) |
| `cache_aware_epoch` | 2,018,060 | 1,669,632 | 82.7% | 14 | **1.079025 (−14.4%)** |

Qwen CNY pricing (`0.8` miss / `0.16` hit / `2.0` out per 1M, `v3-full-module-b-qwen.json`):

| Arm | Total input tokens | Cache read tokens | Cache hit rate | Cache busts | Effective cost (CNY) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `vanilla_baseline` | 3,710,994 | 3,450,240 | 93.0% | 0 | 0.792800 |
| `elide_superseded_writes` | 3,567,346 | 3,222,976 | 90.3% | 8 | 0.823330 (+3.9%) |
| `naive_per_turn_prune` | 1,509,035 | 848,896 | 56.2% | 100 | 0.696096 (−12.2%) |
| `cache_aware_epoch` | 2,021,800 | 1,673,600 | 82.8% | 14 | **0.578493 (−27.0%)** |

Reading: under DeepSeek's 10:1 cache discount, naive per-turn pruning halves raw token count and still costs +22.1% more than vanilla because it rebuilds the prefix 100 times. Epoch-batched pruning pays the rebuild 14 times instead of 100 and beats both `vanilla_baseline` and `naive_per_turn_prune` under both pricing tables (−14.4% DeepSeek / −27.0% Qwen vs vanilla).

### B2 — Loop and stagnation detection

Stagnation recall `6/6` (100%), hard-stopped `6/6`, false-positive rate `0/4`
(0%). Exact loops stop at turn 4 (4/8 tool executions), period-2 ping-pong at
turn 6 (6/10), argument-jitter stagnation at turn 4. All four legitimate-work
guards — file pagination, batch search, iterative fix after a changing error
class, post-write re-read — stay untouched.

### B3 — Read-only tool result cache and write invalidation

Overall cache hit rate `12/30` (40.0%), stale reads `0` (safety 100%).
`web_search` / `web_fetch` reach 50% dedup within a thread and across subagents;
`read_file` reaches 57.1%. Write and `bash` invalidation cases keep hit rate at
0% on purpose: a conservative miss is the correct outcome there, and the error
case never serves a cached failure.

## Why the dataset has 32- and 40-turn cases

The amortization rule compares the one-time prefix rebuild penalty against the
cache savings of the remaining turns:

```
net_roi = (H + 1) * alpha * delta_tokens - (1 - alpha) * suffix_after_tokens
```

With DeepSeek pricing `alpha = 0.1` (a cached token costs a tenth of a fresh
one), a compaction only pays off when roughly ten turns remain. A 12–16 turn
trajectory compacts late and then cannot repay the rebuild, so it measures the
`force_prune_tokens` ceiling rather than the strategy. On that first dataset the
epoch arm cost 1.5% **more** than vanilla:

| Dataset | `vanilla_baseline` | `cache_aware_epoch` | Delta |
| --- | ---: | ---: | ---: |
| 4 cases, 12–16 turns (`v1-full`) | 0.418860 | 0.425245 | +1.5% |
| 6 cases, 12–40 turns (`v4-long-horizon`) | 1.259798 | 1.079025 | −14.4% |

Both numbers belong in any writeup. The short-horizon result is the honest
boundary of the strategy: below a ~10-turn remaining horizon, amortized pruning
does not beat doing nothing, and the middleware's own ROI gate should decline to
compact.

## What this benchmark does not prove

- **No live DeepSeek run.** The repo has a `DASHSCOPE_API_KEY` only. Suite B1
  uses `DeepSeekPrefixCacheSimulator`, which models the documented 64-token
  block prefix cache; it is a model, not a measurement.
- **The live probe targets Qwen.** `probe_live_cache.py` verifies that cache
  hits and busts are observable through `patched_deepseek.py`'s
  `input_token_details["cache_read"]` path, but Qwen and DeepSeek have different
  cache semantics. A DeepSeek-provider probe still needs a key.
- **Synthetic trajectories.** Token shapes are generated, not sampled from real
  runs. Case construction is pinned by the dataset hash, so reruns are
  reproducible but not representative.

## Live `qwen-plus` ablations (real DashScope API)

### 1. Live 3-arm 10-turn prompt-cache ablation (`results/live-qwen-ablation.json`, total ¥0.1948)

| Arm | Input tokens | Cache read tokens | Cache hit rate | Epochs | Effective cost (CNY) | Latency (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vanilla_baseline` | 147,556 | 50,048 | 33.9% | 0 | 0.086274 | 28.01 |
| `naive_per_turn_prune` | 67,777 | 12,928 | 19.1% | 0 | 0.046244 | 19.77 |
| `cache_aware_epoch` | 100,246 (−32.1%) | 28,480 | 28.4% (+49% rel. vs naive) | 1 | **0.062293 (−27.8% vs vanilla)** | 24.27 |

Key empirical finding: on turns 8–9 after its single epoch compaction, `cache_aware_epoch` reached **99.2% / 98.9%** real DashScope KV cache hit rates. However, DashScope's *implicit* cache (without explicit `cache_control` breakpoints) is replica-local under load balancing, so even append-only `vanilla_baseline` saw cold-replica misses on turns 2–6 (33.9% overall hit rate vs 93.0% under sticky prefix routing). This empirically confirms that the effective amortization ratio should incorporate observed runtime cache stickiness `p_hit` (`alpha_eff = 1 - p_hit * (1 - alpha)`): high-stickiness providers (DeepSeek/Anthropic/explicit breakpoints) penalize per-turn pruning heavily, whereas low-stickiness load-balanced replicas lower the rebuild penalty.

### 2. Live real-agent multi-step ablation (`results/live-agent-ablation.json`, total ¥0.0275)

Real `qwen-plus` inside real LangChain `create_agent` graphs + production DeerFlow middlewares + isolated local filesystem tools:

- **B2 Stagnation trap** (unfixable missing SDK + HTTP 403 docs):
  - `baseline_b2` (pre-upgrade): `11` tool execs, `12` model calls, `warned=False`, `hard_stopped=False`, `¥0.012655`, `43.01s`
  - `upgraded_b2` (Module B2): **`5` tool execs (−54.5%)**, **`6` model calls (−50.0%)**, `warned=True`, `hard_stopped=True` (`loop_capped`), **`¥0.003681` (−70.9%)**, **`15.47s` (−64.0%)**
- **B2 Iterative debugging false-positive guard** (2 sequential real Python bugs: `ImportError` → edit → `AssertionError` → edit → pass):
  - **`Tests Passed on Disk: True`**, `6` tool execs, **`False Positive: False` (0 false warnings)**, `¥0.005320`
- **B3 Cross-subagent tool cache & post-write invalidation** (Lead + 2 subagents sharing `thread_id`, followed by live `str_replace` + re-read):
  - `b3_cache_disabled`: `7/7` backend execs (`0.0%` hit), `0` stale reads, `¥0.003288`
  - `b3_cache_enabled`: **`4/7` backend execs (−42.9%; 3/3 redundant subagent reads 100% cached)**, **`0` stale reads (`Post-Write Fresh: True`)**, **`¥0.002592` (−21.2%)**

Live testing also uncovered and fixed two real production edge cases missed by synthetic sequential tests:
1. **Parallel tool-batch write/read race in `ToolResultCacheMiddleware`**: `qwen-plus` issued `[str_replace, read_file]` in a single `AIMessage`, causing an in-memory cache hit to beat concurrent disk I/O before `finally:` invalidation ran; fixed with pre+post double-invalidation and an in-flight write barrier (`test_concurrent_write_in_flight_prevents_stale_cache_hit_and_stale_repopulation`).
2. **Divergent-command identical-error stagnation in `LoopDetectionMiddleware`**: `qwen-plus` varied shell commands enough to drop Jaccard similarity below 0.5 while hitting the exact same `ModuleNotFoundError` 9 times; fixed via Layer 1.5c same-tool consecutive concrete-error-signature stagnation detection that resets cleanly after any file write or successful execution.

### 3. Multi-Agent Repo Audit & Repair 3-Arm E2E Ablation (`repo_audit_e2e.py`)

Combines the standalone `deerflow-extension-repo-auditor` package (AST DAG planner + SQLite WAL transactional board) with the full Module B middleware stack (`CacheAwareContextMiddleware` + `SubagentBlackboardMiddleware` + `ToolResultCacheMiddleware` + `TokenUsageMiddleware` + `LoopDetectionMiddleware`) on a 5-module fixture repository (shared hot `core/config.py`, 2 real bugs, downstream `checkout`, and an unsolvable SDK trap):

- **Offline deterministic (`results/repo-audit-e2e-offline.json`, zero API cost, real middlewares + real on-disk `pytest`)**:
  - `vanilla_qwen_plus`: `20` backend execs, `0` B3 hits, `PASS`, `0` FP, `¥0.017579`
  - `full_stack_qwen_plus`: `17` backend execs, `2` B3 hits (`2` Singleflight coalesced), `b2_trap_hard_stopped=True`, `blackboard_advisories_shared=1`, `b1_breakpoints_emitted=True`, `PASS`, `0` FP, `¥0.016830` (**−4.3%**)
  - `full_stack_tiered` (`qwen-plus` + `qwen-turbo`): `17` backend execs, `2` B3 hits (`2` coalesced), `PASS`, `0` FP, **`¥0.010073` (−42.7%)**
- **Live DashScope (`results/repo-audit-e2e-live.json`, real `qwen-plus` Fixer + `qwen-flash` read-only parallel Explorers + real on-disk `pytest`)**:
  - `vanilla_qwen_plus`: `38.49s`, `12` backend execs (`9` `read_file`), `0` B3 hits, `PASS (2/2)`, `¥0.007178`
  - `full_stack_qwen_plus`: `31.12s` (**−19.1%**), `8` backend execs (`5` `read_file`, **4 B3 hits / 44.4%**), `PASS (2/2)`, `¥0.007207`
  - `full_stack_tiered`: **`26.87s` (−30.2%)**, `8` backend execs (`5` `read_file`, **4 B3 hits / 44.4%**), `PASS (2/2)`, `0` FP, **`¥0.004484` (−37.5%)**

Live testing also validated two additional systems lessons:
1. **Least-privilege role separation unlocks B3 caching**: scoping Explorers to read-only `[read_file]` avoided parallel `bash(pytest)` calls triggering B3's fail-closed workspace write barrier (`0% -> 44.4%` B3 read hit rate).
2. **Explicit `cache_control` prefix-length boundary (verified both sides live)**:
   - Short-prefix (~50-token system prompt, below DashScope's 1,024-token explicit minimum): explicit `cache_control` dropped `cache_read_tokens` from `5,824` to `2,904`.
   - Long-prefix (`results/live-explicit-cache-probe.json`, ~3,900-token system prompt on `qwen-plus`, isolated per-arm salt): explicit `cache_control` lifted warm-turn hit rate from **31.4% to 97.7%** (overall `23.8% -> 74.0%`) and cut real bill by **−47.8%** (`¥0.010842 -> ¥0.005663`), with `non_invasive_original_messages_preserved=True`.

### 4. Production-Scale AST + SQLite WAL & Real Multi-Process Redis 7 Stress

- **Production repo scale (`results/repo-scale-bench.json`)**: `scan_repository_dag` on real `backend/packages/harness/deerflow` (**857 Python files**, 38 shards, 31 DAG layers, 29 shared hot shards) + 16 threads x 20 items (`320` concurrent SQLite WAL `BEGIN IMMEDIATE` claims) -> `exact_one_winner=True`, `duplicate_claims=0`, `sqlite_errors=0`, P50 `1.15 ms`.
- **Real Redis 7 multi-process Lua stress (`redis_stress_bench.py`)**: executed on every CI push in `.github/workflows/module-b-ci.yml` against a live `redis:7-alpine` service container (3 reader OS processes + 1 writer OS process across 20 write epochs -> `0` stale reads; 4-process hot-key URL dedup; unreachable-Redis fail-open check).

## Result Artifacts Retained

- `v0-baseline`: initial pre-fix baseline (exposed the 4 Turn-2 `ToolErrorHandlingMiddleware` cache busts).
- `v3-full-module-b-qwen` & `v4-long-horizon`: final offline 12-40 turn benchmarks under Qwen and DeepSeek pricing (earlier intermediate `v0.1`/`v1`/`v2` snapshots were pruned to keep the diff concise and remain in git history).
- `live-qwen-probe`, `live-qwen-ablation`, `live-agent-ablation`, `live-suite-v2`, `live-explicit-cache-probe`: live DashScope `qwen-plus` evidence.
- `repo-audit-e2e-offline`, `repo-audit-e2e-live`, `repo-scale-bench`: 3-arm Multi-Agent Repo Auditor ablations and 857-file production scalability evidence.
