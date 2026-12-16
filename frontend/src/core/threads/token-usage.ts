import type { TokenUsage } from "@/core/messages/usage";

import type { ThreadTokenUsageResponse } from "./types";

export function threadTokenUsageQueryKey(threadId?: string | null) {
  return ["thread-token-usage", threadId] as const;
}

export function retainThreadTokenUsagePlaceholder(
  previous: ThreadTokenUsageResponse | null | undefined,
  threadId?: string | null,
): ThreadTokenUsageResponse | undefined {
  return previous && previous.thread_id === threadId ? previous : undefined;
}

export function threadTokenUsageToTokenUsage(
  usage: ThreadTokenUsageResponse | null | undefined,
): TokenUsage | null {
  if (!usage) {
    return null;
  }
  return {
    inputTokens: usage.total_input_tokens ?? 0,
    outputTokens: usage.total_output_tokens ?? 0,
    totalTokens: usage.total_tokens ?? 0,
  };
}

export interface ContextUsage {
  tokenCount: number;
  maxContextTokens: number | null;
  percentage: number | null;
}

export function selectContextUsage(
  usage: ThreadTokenUsageResponse | null | undefined,
): ContextUsage | null {
  if (!usage?.context_usage) {
    return null;
  }
  const { token_count, max_context_tokens, percentage } = usage.context_usage;
  return {
    tokenCount: token_count ?? 0,
    maxContextTokens: max_context_tokens ?? null,
    percentage: percentage ?? null,
  };
}

export interface PromptCacheTelemetry {
  steps: number;
  cacheReadTokens: number;
  cacheMissTokens: number;
  overallHitRate: number;
  cacheBustCount: number;
  lastSuspectedCause: string | null;
}

export interface ToolCacheTelemetry {
  hits: number;
  misses: number;
  invalidations: number;
  bypasses: number;
  coalescedHits: number;
  hitRate: number;
}

export interface ThreadCacheTelemetry {
  promptCache: PromptCacheTelemetry | null;
  toolCache: ToolCacheTelemetry | null;
}

export function formatCacheHitRate(rate: number | null | undefined): string {
  if (typeof rate !== "number" || !Number.isFinite(rate)) {
    return "0.0%";
  }
  const clamped = Math.min(1, Math.max(0, rate));
  return `${(clamped * 100).toFixed(1)}%`;
}

export function selectCacheTelemetry(
  usage: ThreadTokenUsageResponse | null | undefined,
): ThreadCacheTelemetry | null {
  if (!usage) {
    return null;
  }

  const rawPrompt = usage.prompt_cache_economics;
  const promptCache: PromptCacheTelemetry | null =
    rawPrompt &&
    (rawPrompt.steps > 0 ||
      rawPrompt.total_cache_read_tokens > 0 ||
      rawPrompt.cache_bust_count > 0)
      ? {
          steps: rawPrompt.steps ?? 0,
          cacheReadTokens: rawPrompt.total_cache_read_tokens ?? 0,
          cacheMissTokens: rawPrompt.total_cache_miss_tokens ?? 0,
          overallHitRate: rawPrompt.overall_cache_hit_rate ?? 0,
          cacheBustCount: rawPrompt.cache_bust_count ?? 0,
          lastSuspectedCause: rawPrompt.last_suspected_cause ?? null,
        }
      : null;

  const rawTool = usage.tool_result_cache;
  const toolCache: ToolCacheTelemetry | null =
    rawTool &&
    (rawTool.hits > 0 ||
      rawTool.misses > 0 ||
      rawTool.invalidations > 0 ||
      rawTool.bypasses > 0 ||
      rawTool.coalesced_hits > 0)
      ? {
          hits: rawTool.hits ?? 0,
          misses: rawTool.misses ?? 0,
          invalidations: rawTool.invalidations ?? 0,
          bypasses: rawTool.bypasses ?? 0,
          coalescedHits: rawTool.coalesced_hits ?? 0,
          hitRate: rawTool.hit_rate ?? 0,
        }
      : null;

  if (!promptCache && !toolCache) {
    return null;
  }
  return { promptCache, toolCache };
}
