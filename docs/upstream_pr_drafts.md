# Upstream PR Drafts for `bytedance/deer-flow`

Ready-to-paste GitHub PR titles, descriptions, root-cause analyses, and test plans corresponding to the local cherry-picked `pr/*` branches cut cleanly from `main` (`56370da54a5c`).

---

## PR #1 (Recommended First Submission — Smallest Diff, Highest Merge Probability)

- **Branch**: `pr/turn1-tool-result-contract-cache`
- **Title**: `fix(middleware): inject tool result contract on Turn 1 when tools are bound to avoid Turn-2 KV prefix cache bust`

### Body

```markdown
## Summary

Fixes an unintended Turn-2 KV prefix cache invalidation in `ToolErrorHandlingMiddleware._model_request`.

### Root Cause

Previously, `ToolErrorHandlingMiddleware._model_request` only appended `_TOOL_RESULT_CONTRACT` to `request.system_message` when `messages_changed` was `True` (i.e. once a `ToolMessage` had already been projected on Turn 2).

As a result, every tool-using agent run sent:
- **Turn 1**: `SystemMessage` *without* `_TOOL_RESULT_CONTRACT`
- **Turn 2**: `SystemMessage` *with* `_TOOL_RESULT_CONTRACT` appended at message index `0`

Mutating index `0` on Turn 2 invalidates the entire Turn-1 system prompt KV prefix cache on providers that perform prefix-based prompt caching (DeepSeek, Anthropic, OpenAI, Qwen).

### Fix

Set `needs_contract = messages_changed or bool(getattr(request, "tools", None))` in `ToolErrorHandlingMiddleware._model_request`:
- Tool-using runs receive the static `_TOOL_RESULT_CONTRACT` starting on Turn 1, keeping the `SystemMessage` byte-identical across Turn 1 and Turn 2+.
- Pure-chat runs with no bound tools (`request.tools` empty/None) remain completely unchanged (zero extra tokens).
- Existing `_TOOL_RESULT_CONTRACT_KEY` re-entrancy guard prevents duplicate appends across retries or re-entered turns.

### Measured Impact (Deterministic 64-token Block Prefix-Cache Simulator)

Across 4 multi-turn trajectories (12-16 turns, 7.2-8.0KB system prompt, DeepSeek CNY 2.0/0.2 pricing):
- **Turn-2 cache busts**: `4 -> 0` (100% eliminated)
- **Overall cache hit rate**: `86.8% -> 87.6%`
- **Effective billed cost**: `-3.2%` with zero behavioral regressions

### Test Plan

- Added regression test `test_bound_tools_keep_system_prompt_prefix_identical_across_turn_1_and_turn_2` in `backend/tests/test_tool_result_model_view.py`.
- Verified `pytest tests/test_tool_result_model_view.py tests/test_system_message_coalescing_middleware.py -q` (all passing).
- Verified `ruff check` and `ruff format --check`.
```

---

## PR #2 (Core Reliability Upgrade — `LoopDetectionMiddleware` v2)

- **Branch**: `pr/loop-detection-stagnation-v2`
- **Title**: `feat(loop-detection): add post-edit error-class progress awareness, ping-pong cycle, and error-stagnation detection`

### Body

```markdown
## Summary

Upgrades `LoopDetectionMiddleware` (`backend/packages/harness/deerflow/agents/middlewares/loop_detection_middleware.py`) and `LoopDetectionConfig` (`backend/packages/harness/deerflow/config/loop_detection_config.py`) to close three real-world stagnation and false-positive gaps while preserving 100% compatibility with Layer 1 exact-hash semantics, `(thread_id, run_id)` run scoping, `consume_stop_reason()`, and `release_policy_parameters()`.

### Motivation & Gaps Addressed

1. **False positives during legitimate iterative debugging**: `_tool_result_hash` previously collapsed all errors to `"error"` even after a file edit, causing legitimate `bash(ImportError) -> str_replace -> bash(AssertionError) -> str_replace -> pass` flows to accumulate loop counts.
2. **Alternating period-k ping-pong loops (`A -> B -> A -> B`)**: Single-turn exact hashes never trigger when an agent alternates `str_replace -> failing bash -> str_replace -> failing bash` or `web_search -> HTTP 403 web_fetch`.
3. **Argument-jitter and divergent-command identical-error stagnation**: Rewording `web_search` queries or varying `bash` commands/flags produces distinct hashes on every turn even when hitting the exact same concrete error class (`ModuleNotFoundError`, `HTTP_403`, `EmptyOrNotFound`) with zero intervening file edits.

### Key Design Decisions

- **Edit-boundary error-class differentiation**: Distinguishes concrete error signatures (e.g. `ImportError` vs `AssertionError`) only after a completed file write; without an intervening edit, repeated errors continue collapsing cleanly so existing retry-counter tests stay intact.
- **Layer 1.5a (`pingpong_cycle`)**: Detects period-2/3 multi-tool semantic cycles containing at least one repeating error step (leaving pure-success polling/workflow tests governed by Layer 1).
- **Layer 1.5b/c (`jitter_stagnation` & `_check_error_stagnation`)**: Combines normalized token Jaccard similarity with same-tool consecutive concrete-error-signature stagnation (resetting immediately after any file write or successful execution). `read_file` stays excluded to guarantee 0% false positives on sequential file pagination.
- **Structured recovery hints**: Warnings identify the repeating pattern and concrete error class instead of generic repetition text.

### Measured Impact

- **Offline 10-case benchmark** (6 stagnation traps + 4 legitimate-work false-positive guards):
  - Stagnation recall: `66.7% (4/6) -> 100.0% (6/6)`
  - False-positive rate: `25.0% (1/4) -> 0.0% (0/4)`
  - Wasted tool executions on stagnation cases: `41/52 -> 28/52 (-31.7%)`
- **Live `qwen-plus` multi-step agent verification**:
  - Unfixable SDK/403 trap: `11 -> 5` tool execs (`-54.5%`), cost `-70.9%`, latency `-64.0%`, cleanly terminated with `loop_capped`.
  - Real 2-bug iterative debugging (`ImportError` -> `AssertionError` -> pass): passed on disk with `0` false-positive warnings.

### Test Plan

- Added `TestStagnationCycleAndJitterDetection` (4 tests covering ping-pong cycles, bash flag jitter, divergent-command identical-error stagnation, and 0-FP iterative debugging) in `backend/tests/test_loop_detection_middleware.py`.
- Updated `backend/docs/LOOP_DETECTION.md`.
- Verified `pytest tests/test_loop_detection_*.py tests/test_middleware_release_policy.py -q` (all passing), `ruff check`, and `ruff format --check`.
```

---

## PR #3 (Opt-In Performance Feature — `ToolResultCacheMiddleware`)

- **Branch**: `pr/tool-result-cache-middleware`
- **Title**: `feat(middleware): add opt-in thread-scoped ToolResultCacheMiddleware with pre/post in-flight write barrier`

### Body

```markdown
## Summary

Adds an opt-in, thread-scoped read-only tool result cache (`ToolResultCacheMiddleware`, disabled by default in `ToolResultCacheConfig`) shared across lead and subagent executions on the same `thread_id`.

### Key Capabilities & Safety Invariants

- **Placement & Receipt Safety**: Wired in `_build_runtime_middlewares` inside `ToolReceiptMiddleware` / `GuardrailMiddleware` / `ReadBeforeWriteMiddleware` and outer of `ToolErrorHandlingMiddleware`, ensuring denied calls never hit cache, cache hits still generate valid receipts, and errors / partial results are never cached.
- **Normalization & Scoped Freshness**: Canonicalizes `web_search` queries, `web_fetch` URLs, and `read_file` paths/line ranges; uses TTL for web tools and per-file + workspace epochs for filesystem reads.
- **Pre+Post Double-Invalidation & In-Flight Write Barrier**: Guards against parallel tool-batch races (e.g., an LLM emitting `[str_replace, read_file]` in a single `AIMessage` executed concurrently by LangGraph `ToolNode`). Writes pre-invalidate and raise an in-flight barrier before disk I/O begins so concurrent reads bypass cache and cannot repopulate stale entries, followed by post-invalidation in `finally:`.
- **Zero Blocking I/O in Production**: Purely in-memory bounded LRU buckets (`vcr_mode="off"` by default; optional offline `record`/`replay` cassette hook for deterministic evaluation).
- **Transform Trail**: Stamps `append_tool_transform(..., "cached_result")` on hits and `"vcr_replay"` on replays.

### Test Plan

- Added `backend/tests/test_tool_result_cache_middleware.py` (9 tests: web normalization & TTL, cross-subagent sharing, selective file-write invalidation, conservative `bash` invalidation, error/partial bypass, async `create_agent` integration, runtime builder wiring, multi-threaded concurrent write-in-flight barrier regression, and VCR record/replay).
- Documented architecture and invariants in `backend/docs/tool-result-cache.md`.
```
