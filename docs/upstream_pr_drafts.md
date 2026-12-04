# Upstream PR Drafts for `bytedance/deer-flow` (Exact `.github/pull_request_template.md` Format)

All sections strictly match `bytedance/deer-flow/.github/pull_request_template.md` (including `Surface area`, `Bug fix verification`, `Test footprint`, `Validation`, and `AI assistance`).

---

## PR #1 (Recommended First Submission — Smallest Diff, Highest Merge Probability)

- **Branch**: `pr/turn1-tool-result-contract-cache` (`51a8094be`, 2 files, `+59 / -1`)
- **Title**: `fix(middleware): inject tool result contract on Turn 1 when tools are bound to avoid Turn-2 KV prefix cache bust`

### Body (Paste directly into GitHub PR description)

```markdown
## Why

- **Trigger**: While benchmarking prompt-cache hit rates on multi-turn tool-using agent runs, every vanilla run suffered a guaranteed Turn-2 KV prefix cache bust at message index `0` (`SystemMessage`), even with all pruning/summarization disabled.
- **Root cause & pain**: `ToolErrorHandlingMiddleware._model_request` only appended the static `_TOOL_RESULT_CONTRACT` to `request.system_message` once `messages_changed` became `True` (i.e. on Turn 2 after the first `ToolMessage` arrived). Mutating `SystemMessage` at index `0` on Turn 2 invalidates the entire Turn-1 system prompt KV prefix cache on prefix-caching providers (DeepSeek, Anthropic, OpenAI, Qwen).

## What changed

- `ToolErrorHandlingMiddleware._model_request` now injects the static `_TOOL_RESULT_CONTRACT` starting on Turn 1 whenever `bool(getattr(request, "tools", None))` is `True`, keeping the system prompt prefix byte-identical across Turn 1 and Turn 2+.
- Tool-free pure-chat runs (`request.tools` empty/`None`) remain unchanged (zero extra tokens).
- The existing `_TOOL_RESULT_CONTRACT_KEY` re-entrancy guard continues preventing duplicate appends across retries and subsequent turns.

## Surface area

- [ ] **Frontend UI** — page / component / setting / interaction under `frontend/`
- [ ] **Backend API** — endpoint / SSE event / request-response shape under `backend/app`
- [x] **Agents / LangGraph** — agent node, graph wiring, `langgraph.json`, or prompt change
  - Prompt-layer self-check: `_TOOL_RESULT_CONTRACT` is a hardcoded, framework-owned static string constant already defined in `tool_error_handling_middleware.py`. No user-supplied or model-supplied text is interpolated; only the turn on which this static contract is attached shifts from Turn 2 to Turn 1 when tools are bound.
- [ ] **Sandbox** — `docker/` or sandboxed execution
- [ ] **Skills** — change under `skills/`
- [ ] **Dependencies** — new/upgraded entry in `backend/pyproject.toml` or `frontend/package.json`
- [ ] **Default behavior change** — changes existing behavior without the user opting in
- [ ] **Docs / tests / CI only** — no runtime behavior change

## Bug fix verification

- **Existing suite + test case that reproduces the bug**: `backend/tests/test_tool_result_model_view.py::test_bound_tools_keep_system_prompt_prefix_identical_across_turn_1_and_turn_2`
- **Did it go red on `main` and green on this branch?**: **yes** — failed on `main` (`56370da54`) with `AssertionError: assert 'Stable system prompt.' == 'Stable system prompt.\n\nTool-result JSON envelopes ...'`, and passed on `pr/turn1-tool-result-contract-cache` (`61 passed in 8.53s`).

## Test footprint

- **Net test line delta**: `+47 / -0` in `backend/tests/test_tool_result_model_view.py`.
- **Merged or pruned old tests?**: `no` — no existing test verified Turn-1 vs Turn-2 `SystemMessage` prefix stability across tool-bound requests.

## Validation

- Ran on `pr/turn1-tool-result-contract-cache`:
  - `pytest tests/test_tool_result_model_view.py tests/test_system_message_coalescing_middleware.py -q` -> **61 passed**
  - Confirmed regression test fails on clean `main` (`56370da54`) before the fix.
  - Confirmed `ruff check` and `ruff format --check` pass cleanly.
- Measured deterministic 64-token block prefix-cache impact across 4 multi-turn trajectories (12-16 turns): Turn-2 cache busts dropped `4 -> 0`, effective cost `-3.2%`.

## AI assistance

**Tool(s) used:** Antigravity (Gemini)

**How you used it:** Assisted with root-cause trace analysis on the middleware chain, drafting the Turn-1 bound-tools check and regression test, and running verification commands.

- [x] I've read and understand every line of this change and take responsibility for it — it's not unreviewed AI output.
```

---

## PR #2 (Core Reliability Upgrade — `LoopDetectionMiddleware` v2)

- **Branch**: `pr/loop-detection-stagnation-v2` (`d60fcb94a`, 4 files, `+733 / -30`)
- **Title**: `feat(loop-detection): add post-edit error-class progress, ping-pong cycle, and error-stagnation detection`

### Body (Paste directly into GitHub PR description)

```markdown
## Why

- **Trigger**: On multi-step coding and research trajectories, Layer 1 exact call-set hashing in `LoopDetectionMiddleware` exhibited two complementary failure modes:
  1. **False positives on legitimate iterative debugging**: collapsing every error to `"error"` even after a file edit caused `bash(ImportError) -> str_replace -> bash(AssertionError) -> str_replace -> pass` to accumulate loop counts.
  2. **Missed stagnation loops**: alternating period-$k$ ping-pong cycles (`str_replace -> failing bash -> str_replace -> failing bash`, `web_search -> HTTP 403 web_fetch`) and reworded queries / divergent bash commands hitting the exact same concrete error class (`ModuleNotFoundError`, `HTTP_403`) produced fresh call hashes every turn and never tripped Layer 1.
- **Pain addressed**: Cuts wasted tool calls, latency, and token spend on unrecoverable stagnation loops without interrupting legitimate file pagination, batch research, or iterative bug fixes.

## What changed

- **Edit-boundary error-class progress**: Distinguishes concrete error signatures (`ImportError`, `AssertionError`, `HTTP_403`, etc.) after a completed file write, while preserving no-edit error collapsing so existing retry-counter contracts remain intact.
- **Layer 1.5 stagnation detectors** (config-gated via `LoopDetectionConfig`, preserving all Layer 1 semantics, `(thread_id, run_id)` scoping, `consume_stop_reason()`, and `release_policy_parameters()`):
  - `pingpong_cycle`: detects period-2/3 multi-tool semantic cycles containing at least one repeating error step.
  - `jitter_stagnation` + `_check_error_stagnation`: detects both high-Jaccard argument-jitter loops and same-tool consecutive identical-error stagnation even when command/query tokens diverge, resetting immediately after any file write or successful execution. `read_file` stays excluded to guarantee 0% false positives on sequential pagination.
- **Structured recovery hints**: Warnings identify the repeating pattern and concrete error class instead of generic repetition text.
- Updated `backend/docs/LOOP_DETECTION.md` with Layer 1.5 semantics.

## Surface area

- [ ] **Frontend UI** — page / component / setting / interaction under `frontend/`
- [ ] **Backend API** — endpoint / SSE event / request-response shape under `backend/app`
- [x] **Agents / LangGraph** — agent node, graph wiring, `langgraph.json`, or prompt change
  - Prompt-layer self-check: warning messages are framework-owned templates formatted only with tool names and normalized exception/HTTP error class labels (`_EXCEPTION_CLASS_RE` / `HTTP_<code>`), never raw tool output or user-supplied text, and ride the existing transient `HumanMessage(name="loop_warning")` injection channel.
- [ ] **Sandbox** — `docker/` or sandboxed execution
- [ ] **Skills** — change under `skills/`
- [ ] **Dependencies** — new/upgraded entry in `backend/pyproject.toml` or `frontend/package.json`
- [x] **Default behavior change** — `stagnation_detection_enabled` defaults to `True` in `LoopDetectionConfig` (can be disabled via config; Layer 1 exact-hash thresholds and existing `release_policy_parameters()` keys are preserved).
- [ ] **Docs / tests / CI only** — no runtime behavior change

## Test footprint

- **Net test line delta**: `+118 / -0` in `backend/tests/test_loop_detection_middleware.py` (`TestStagnationCycleAndJitterDetection`: 4 tests covering ping-pong cycles, bash flag jitter, divergent-command identical-error stagnation, and 0-FP iterative debugging).
- **Merged or pruned old tests?**: `no` — all 187 existing loop-detection tests remain untouched and green to prove zero regressions.

## Validation

- Ran on `pr/loop-detection-stagnation-v2`:
  - `pytest tests/test_loop_detection_middleware.py tests/test_loop_detection_result_progress.py tests/test_loop_detection_config.py tests/test_loop_detection_stop_reason.py -q` -> **191 passed in 13.83s**
  - `ruff check` and `ruff format --check` pass cleanly.
- Offline 10-case benchmark: stagnation recall `66.7% -> 100.0% (6/6)`, false-positive rate `25.0% -> 0.0% (0/4)`, stagnation wasted tool executions `-31.7%`.
- Live `qwen-plus` multi-step agent verification: SDK/403 stagnation trap `-50.0%` tool execs / `-56.1%` cost; edit-test ping-pong trap `-72.7%` tool execs / `-80.1%` cost; real 2-bug iterative debugging passed on disk with `0` false positives.

## AI assistance

**Tool(s) used:** Antigravity (Gemini)

**How you used it:** Assisted with designing Layer 1.5 detection boundaries, writing the implementation and regression tests, and executing offline and live `qwen-plus` ablations.

- [x] I've read and understand every line of this change and take responsibility for it — it's not unreviewed AI output.
```

---

## PR #3 (Opt-In Performance Feature — `ToolResultCacheMiddleware`)

- **Branch**: `pr/tool-result-cache-middleware` (`e7793dca1`, 7 files, `+1184`)
- **Title**: `feat(middleware): add opt-in thread-scoped ToolResultCacheMiddleware with pre/post in-flight write barrier`

*(Follow the same template structure; opt-in `enabled=False` by default so default middleware-count contracts and existing deployments are completely unaffected. Includes 9 tests in `backend/tests/test_tool_result_cache_middleware.py` covering cross-subagent sharing, selective write & conservative `bash` invalidation, multi-threaded concurrent write-in-flight race protection, and offline VCR record/replay.)*
