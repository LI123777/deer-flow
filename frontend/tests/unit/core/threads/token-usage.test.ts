import { expect, test } from "@rstest/core";
import { QueryClient, QueryObserver } from "@tanstack/react-query";

import {
  formatCacheHitRate,
  retainThreadTokenUsagePlaceholder,
  selectCacheTelemetry,
  selectContextUsage,
  threadTokenUsageQueryKey,
  threadTokenUsageToTokenUsage,
} from "@/core/threads/token-usage";
import type { ThreadTokenUsageResponse } from "@/core/threads/types";

test("maps backend thread token usage to UI token usage", () => {
  const response: ThreadTokenUsageResponse = {
    thread_id: "thread-1",
    total_input_tokens: 90,
    total_output_tokens: 60,
    total_tokens: 150,
    total_runs: 2,
    by_model: { unknown: { tokens: 150, runs: 2 } },
    by_caller: {
      lead_agent: 120,
      subagent: 25,
      middleware: 5,
    },
  };

  expect(threadTokenUsageToTokenUsage(response)).toEqual({
    inputTokens: 90,
    outputTokens: 60,
    totalTokens: 150,
  });
});

test("returns null when backend thread token usage is unavailable", () => {
  expect(threadTokenUsageToTokenUsage(null)).toBeNull();
  expect(threadTokenUsageToTokenUsage(undefined)).toBeNull();
});

test("retains placeholder usage only for the current thread", () => {
  const response: ThreadTokenUsageResponse = {
    thread_id: "thread-1",
    total_input_tokens: 90,
    total_output_tokens: 60,
    total_tokens: 150,
    total_runs: 2,
    by_model: { unknown: { tokens: 150, runs: 2 } },
    by_caller: {
      lead_agent: 120,
      subagent: 25,
      middleware: 5,
    },
  };

  expect(retainThreadTokenUsagePlaceholder(response, "thread-1")).toBe(
    response,
  );
  expect(
    retainThreadTokenUsagePlaceholder(response, "thread-2"),
  ).toBeUndefined();
  expect(retainThreadTokenUsagePlaceholder(null, undefined)).toBeUndefined();
});

test("query observer keeps same-thread data but drops it while a new thread is pending", async () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const threadA: ThreadTokenUsageResponse = {
    thread_id: "thread-a",
    total_input_tokens: 90,
    total_output_tokens: 60,
    total_tokens: 150,
    total_runs: 2,
    by_model: { unknown: { tokens: 150, runs: 2 } },
    by_caller: { lead_agent: 120, subagent: 25, middleware: 5 },
  };
  const threadB: ThreadTokenUsageResponse = {
    ...threadA,
    thread_id: "thread-b",
    total_tokens: 200,
  };
  let queryResult = Promise.resolve(threadA);
  let resolveRefresh: (value: ThreadTokenUsageResponse) => void = () =>
    undefined;
  let resolveThreadB: (value: ThreadTokenUsageResponse) => void = () =>
    undefined;
  const observer = new QueryObserver<ThreadTokenUsageResponse | null>(
    queryClient,
    {
      queryKey: threadTokenUsageQueryKey("thread-a"),
      queryFn: () => queryResult,
      placeholderData: (previous) =>
        retainThreadTokenUsagePlaceholder(previous, "thread-a"),
    },
  );
  const unsubscribe = observer.subscribe(() => undefined);

  try {
    await observer.refetch();
    expect(observer.getCurrentResult().data).toBe(threadA);

    queryResult = new Promise((resolve) => {
      resolveRefresh = resolve;
    });
    const sameThreadRefetch = observer.refetch();
    expect(observer.getCurrentResult().data).toBe(threadA);
    resolveRefresh(threadA);
    await sameThreadRefetch;

    const pendingThreadB = new Promise<ThreadTokenUsageResponse>((resolve) => {
      resolveThreadB = resolve;
    });
    observer.setOptions({
      queryKey: threadTokenUsageQueryKey("thread-b"),
      queryFn: () => pendingThreadB,
      retry: false,
      placeholderData: (previous) =>
        retainThreadTokenUsagePlaceholder(previous, "thread-b"),
    });
    expect(observer.getCurrentResult().data).toBeUndefined();
    expect(observer.getCurrentResult().isPlaceholderData).toBe(false);

    resolveThreadB(threadB);
    await observer.refetch();
    expect(observer.getCurrentResult().data).toBe(threadB);
  } finally {
    resolveRefresh(threadA);
    resolveThreadB(threadB);
    unsubscribe();
    queryClient.clear();
  }
});

const _baseResponse = {
  thread_id: "thread-1",
  total_input_tokens: 0,
  total_output_tokens: 0,
  total_tokens: 0,
  total_runs: 0,
  by_model: {},
  by_caller: { lead_agent: 0, subagent: 0, middleware: 0 },
} satisfies ThreadTokenUsageResponse;

test("selectContextUsage projects the backend block to UI shape", () => {
  const response: ThreadTokenUsageResponse = {
    ..._baseResponse,
    context_usage: {
      token_count: 350,
      max_context_tokens: 1000,
      percentage: 35,
    },
  };

  expect(selectContextUsage(response)).toEqual({
    tokenCount: 350,
    maxContextTokens: 1000,
    percentage: 35,
  });
});

test("selectContextUsage preserves nullable capacity and percentage", () => {
  const response: ThreadTokenUsageResponse = {
    ..._baseResponse,
    context_usage: {
      token_count: 200,
      max_context_tokens: null,
      percentage: null,
    },
  };

  expect(selectContextUsage(response)).toEqual({
    tokenCount: 200,
    maxContextTokens: null,
    percentage: null,
  });
});

test("selectContextUsage returns null when context_usage is missing", () => {
  expect(selectContextUsage(_baseResponse)).toBeNull();
  expect(
    selectContextUsage({ ..._baseResponse, context_usage: null }),
  ).toBeNull();
  expect(selectContextUsage(null)).toBeNull();
  expect(selectContextUsage(undefined)).toBeNull();
});

test("selectCacheTelemetry extracts prompt KV cache and tool cache economics", () => {
  const response: ThreadTokenUsageResponse = {
    ..._baseResponse,
    prompt_cache_economics: {
      scope: "thread-1",
      tracked_threads: 1,
      steps: 4,
      total_input_tokens: 16_000,
      total_cache_read_tokens: 13_600,
      total_cache_miss_tokens: 2_400,
      total_output_tokens: 800,
      overall_cache_hit_rate: 0.85,
      cache_bust_count: 1,
      bust_causes: { system_message_mutated: 1 },
      last_cache_hit_rate: 0.92,
      last_prefix_preserved: true,
      last_suspected_cause: "system_message_mutated",
    },
    tool_result_cache: {
      hits: 6,
      misses: 2,
      invalidations: 1,
      bypasses: 0,
      coalesced_hits: 3,
      hit_rate: 0.75,
    },
  };

  expect(selectCacheTelemetry(response)).toEqual({
    promptCache: {
      steps: 4,
      cacheReadTokens: 13_600,
      cacheMissTokens: 2_400,
      overallHitRate: 0.85,
      cacheBustCount: 1,
      lastSuspectedCause: "system_message_mutated",
    },
    toolCache: {
      hits: 6,
      misses: 2,
      invalidations: 1,
      bypasses: 0,
      coalescedHits: 3,
      hitRate: 0.75,
    },
  });
});

test("selectCacheTelemetry returns null when cache blocks are absent or empty", () => {
  expect(selectCacheTelemetry(_baseResponse)).toBeNull();
  expect(
    selectCacheTelemetry({
      ..._baseResponse,
      prompt_cache_economics: {
        scope: "thread-1",
        tracked_threads: 0,
        steps: 0,
        total_input_tokens: 0,
        total_cache_read_tokens: 0,
        total_cache_miss_tokens: 0,
        total_output_tokens: 0,
        overall_cache_hit_rate: 0,
        cache_bust_count: 0,
        bust_causes: {},
        last_cache_hit_rate: null,
        last_prefix_preserved: null,
        last_suspected_cause: null,
      },
      tool_result_cache: {
        hits: 0,
        misses: 0,
        invalidations: 0,
        bypasses: 0,
        coalesced_hits: 0,
        hit_rate: 0,
      },
    }),
  ).toBeNull();
  expect(selectCacheTelemetry(null)).toBeNull();
});

test("formatCacheHitRate clamps and formats percentage to one decimal place", () => {
  expect(formatCacheHitRate(0.8456)).toBe("84.6%");
  expect(formatCacheHitRate(1.2)).toBe("100.0%");
  expect(formatCacheHitRate(-0.1)).toBe("0.0%");
  expect(formatCacheHitRate(null)).toBe("0.0%");
});
