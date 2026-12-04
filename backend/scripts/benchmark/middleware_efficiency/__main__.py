"""CLI entrypoint for `python -m scripts.benchmark.middleware_efficiency`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .metrics import PRICING_PRESETS
from .report import render_markdown_report
from .runner import run_offline_benchmark


def _build_cache_aware_arm(discount_ratio: float):
    repo_root = Path(__file__).resolve().parents[4]
    ext_root = repo_root / "examples" / "deerflow-extension-cache-aware-context"
    if str(ext_root) not in sys.path:
        sys.path.insert(0, str(ext_root))

    from deerflow_extension_cache_aware_context.pruning import CacheAwareContextMiddleware, CacheAwareOptions

    from deerflow.agents.middlewares.tool_error_handling_middleware import ToolErrorHandlingMiddleware
    from deerflow.agents.middlewares.tool_output_budget_middleware import ToolOutputBudgetMiddleware
    from deerflow.config.tool_output_config import ToolOutputConfig

    def _factory():
        return [
            ToolOutputBudgetMiddleware(ToolOutputConfig(enabled=True, externalize_min_chars=12000, elide_superseded_writes=False)),
            CacheAwareContextMiddleware(
                CacheAwareOptions(
                    enabled=True,
                    trigger_tokens=11000,
                    force_prune_tokens=64000,
                    preserve_recent_messages=6,
                    min_result_chars=1200,
                    edge_chars=240,
                    min_calls_between_epochs=8,
                    cache_hit_discount_ratio=discount_ratio,
                    amortization_horizon_turns=8,
                    min_net_roi_tokens=200,
                )
            ),
            ToolErrorHandlingMiddleware(),
        ]

    return _factory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run DeerFlow Module B middleware efficiency benchmarks.")
    parser.add_argument("--label", default="v0-baseline", help="Run label recorded in provenance.")
    parser.add_argument(
        "--pricing",
        choices=sorted(PRICING_PRESETS.keys()),
        default="deepseek",
        help="Pricing preset for B1 effective cost calculation.",
    )
    parser.add_argument(
        "--enable-b1-cache-aware",
        action="store_true",
        help="Include our Module B1 CacheAwareContextMiddleware arm in Suite B1.",
    )
    parser.add_argument("--enable-b3-cache", action="store_true", help="Enable ToolResultCacheMiddleware for Suite B3.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save JSON results.")
    parser.add_argument("--output-md", type=Path, default=None, help="Optional path to save Markdown report.")
    args = parser.parse_args(argv)

    pricing = PRICING_PRESETS[args.pricing]

    extra_b1_arms = None
    if args.enable_b1_cache_aware:
        extra_b1_arms = {
            "cache_aware_epoch": _build_cache_aware_arm(pricing.cache_hit_discount_ratio),
        }

    tool_cache_factory = None
    if args.enable_b3_cache:
        from deerflow.agents.middlewares.tool_result_cache_middleware import ToolResultCacheMiddleware
        from deerflow.config.tool_result_cache_config import ToolResultCacheConfig

        def _make_tool_cache() -> ToolResultCacheMiddleware:
            return ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True))

        tool_cache_factory = _make_tool_cache

    result = run_offline_benchmark(
        label=args.label,
        tool_cache_middleware_factory=tool_cache_factory,
        extra_b1_arms=extra_b1_arms,
        pricing=pricing,
    )
    md = render_markdown_report(result)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")

    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
