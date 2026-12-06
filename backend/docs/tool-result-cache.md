# Read-only tool result cache

`ToolResultCacheMiddleware` (issue: Module B / B3) deduplicates idempotent
read-only tool calls within a thread. Two subagents researching the same topic,
a re-read after context compaction, or the same URL fetched twice in one run all
currently pay the full network or sandbox cost again; this layer serves the
stored result instead.

It is **off by default**. Enable it in `config.yaml`:

```yaml
tool_result_cache:
  enabled: true
  web_ttl_seconds: 300
  max_entries_per_thread: 128
  max_tracked_threads: 100
```

## Placement and scope

`_build_runtime_middlewares` appends it to the shared tail of the chain, so the
lead agent and every subagent get the same instance. Sharing is what makes the
cross-subagent case work: the cache lives in one store keyed by thread, not in
per-agent state.

The cache is thread-scoped, and `reset(thread_id)` drops that thread's bucket —
the same lifecycle the loop detector and token budget use. Threads are bounded
by `max_tracked_threads` with LRU eviction so a long-lived Gateway does not grow
without limit.

## What is cached

| Tool | Key | Freshness |
| --- | --- | --- |
| `web_search`, `web_fetch` | normalized provider + URL/query + result-shaping arguments | TTL (`web_ttl_seconds`) |
| `read_file` | normalized path + line range | file epoch + workspace epoch |
| `grep`, `glob`, `ls` | normalized pattern/scope/flags | workspace epoch |

Normalization matters more than the key format. `web_fetch` keys include the
arguments that change the returned text (`max_chars`, format), because
`ToolOutputBudgetMiddleware` truncates per call. `read_file` keys include the
line range, because a ranged read is a different question about the same file.

## What is never cached

- A result whose metadata marks a failure. An error is not data, and serving a
  stale failure would hide a recovery.
- `bash` or any file-writing tool. Their side effects are the point.
- A result larger than `max_entry_chars`, so the cache cannot become a second
  copy of the context.
- Anything from a thread whose cache is disabled by config.

## Invalidation

Two epoch counters and an in-flight write barrier, one per thread:

- `begin_file_write(path)` / `end_file_write(path)` wrap `write_file` and
  `str_replace` with **pre+post double-invalidation**: matching entries are
  evicted and the path's epoch is bumped *before* disk mutation starts (so a
  parallel `[str_replace, read_file]` batch from LangGraph `ToolNode` cannot
  serve a stale in-memory cache hit while the write is in flight), concurrent
  reads bypass cache without repopulating stale values, and a second invalidation
  runs in `finally:`. Unrelated file reads remain cached.
- `begin_workspace_write()` / `end_workspace_write()` wrap `bash` / `bash_tool`
  with the same pre+post workspace-epoch barrier, conservatively invalidating
  all file and scan caches for that thread because a shell command can touch any
  path.

A hit also records `append_tool_transform(..., "cached_result")`, so the
transform trail and the UI can tell a served-from-cache result from a fresh one.

## Concurrent Singleflight Coalescing

When multiple parallel tool calls or subagents on the same `thread_id` issue
the exact same (or normalized-equivalent) read-only call at the same instant
before the cache is populated:

- Synchronous callers (`wrap_tool_call`) coordinate on a per-`(thread_id, key)`
  `threading.Event`; async callers (`awrap_tool_call`) coordinate on an
  event-loop-scoped `asyncio.Future` awaited via `asyncio.shield`.
- Only the leader executes the backend handler; waiters receive a deep copy
  stamped with `append_tool_transform(..., "singleflight_coalesced")` and
  increment `ToolCacheStats.coalesced_hits`.
- Safety invariants: singleflight is bypassed whenever a conflicting write
  barrier is active, aborts sharing automatically if an epoch advances
  mid-flight (waiters re-execute cleanly against the fresh post-write state),
  and never shares leader errors or exceptions with waiters.

## Observability

`ToolCacheStats` exposes lookups, hits, coalesced hits, bypasses, invalidations
and a hit rate, available per thread or in aggregate. The offline benchmark in
`backend/scripts/benchmark/middleware_efficiency/` reports the same numbers
across the six B3 scenarios, including the write-invalidation and
error-bypass cases where a 0% hit rate is the correct result.

## Related

- [Tool output persistence](TOOL_OUTPUT_PERSISTENCE.md) in the middleware
  package: the other half of the "do not pay twice" story, which externalizes
  large outputs to disk.
- [Middleware execution flow](middleware-execution-flow.md) for where this sits
  in the chain.