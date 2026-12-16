import { expect, test } from "@rstest/core";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";

import { CacheEfficiencySection } from "@/components/workspace/token-usage-indicator";

test("CacheEfficiencySection renders nothing when telemetry is unavailable", () => {
  const html = renderToStaticMarkup(
    createElement(CacheEfficiencySection, { cacheTelemetry: null }),
  );
  expect(html).toBe("");
});

test("CacheEfficiencySection renders prompt KV cache and tool cache metrics", () => {
  const html = renderToStaticMarkup(
    createElement(CacheEfficiencySection, {
      cacheTelemetry: {
        promptCache: {
          steps: 5,
          cacheReadTokens: 12_500,
          cacheMissTokens: 2_500,
          overallHitRate: 0.8333,
          cacheBustCount: 1,
          lastSuspectedCause: "historical_tool_output_mutated",
        },
        toolCache: {
          hits: 7,
          misses: 3,
          invalidations: 2,
          bypasses: 0,
          coalescedHits: 4,
          hitRate: 0.7,
        },
      },
    }),
  );

  expect(html).toContain('data-testid="cache-efficiency-card"');
  expect(html).toContain("KV Cache Hit");
  expect(html).toContain("83.3%");
  expect(html).toContain("Cached Read");
  expect(html).toContain("Cache Busts");
  expect(html).toContain("historical_tool_output_mutated");
  expect(html).toContain("Tool Cache Hits");
  expect(html).toContain("7/10");
  expect(html).toContain("Singleflight Coalesced");
  expect(html).toContain("Write Invalidations");
});
