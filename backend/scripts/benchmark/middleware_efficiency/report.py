"""Markdown report renderer for middleware_efficiency benchmark results."""

from __future__ import annotations

from typing import Any


def render_markdown_report(result: dict[str, Any]) -> str:
    prov = result["provenance"]
    b1 = result["b1_prompt_cache"]
    b2 = result["b2_loop_stagnation"]
    b3 = result["b3_tool_result_cache"]

    p = b1["pricing"]
    lines: list[str] = [
        f"# Middleware Efficiency Benchmark Report (`{prov['label']}`)",
        "",
        f"- **Mode**: `{prov['mode']}` (synthetic={prov['synthetic']})",
        f"- **Dataset**: `{prov['dataset_version']}` (`sha256:{prov['dataset_sha256'][:12]}`)",
        f"- **Git Revision**: `{prov['git_revision'][:12]}` · **Harness**: `{prov['deerflow_harness_version']}` · **Python**: `{prov['python_version']}`",
        "",
        f"## 1. B1 — Prompt-Cache Economics ({p['currency']} Pricing: {p['input_per_million']} miss / {p['input_cache_hit_per_million']} hit / {p['output_per_million']} out per 1M)",
        "",
        "| Arm | Total Input Tokens | Cache Read Tokens | Cache Hit Rate | Cache Busts | Effective Cost (CNY) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_name, stats in b1["arms"].items():
        lines.append(f"| `{arm_name}` | {stats['total_input_tokens']:,} | {stats['total_cache_read_tokens']:,} | {stats['overall_cache_hit_rate'] * 100:.1f}% | {stats['total_cache_busts']} | {stats['total_effective_cost_cny']:.6f} |")

    lines.extend(
        [
            "",
            "## 2. B2 — Loop & Stagnation Detection",
            "",
            f"- **Stagnation Recall**: `{b2['stagnation_caught']}/{b2['stagnation_cases_total']}` ({b2['stagnation_recall'] * 100:.1f}%)"
            f" · **Hard-Stopped**: `{b2['stagnation_hard_stopped']}/{b2['stagnation_cases_total']}`"
            f" · **False-Positive Rate**: `{b2['false_positives']}/{b2['legitimate_cases_total']}` ({b2['false_positive_rate'] * 100:.1f}%)",
            "",
            "| Case ID | Category | Expect Stop | Warn Turn | Hard Stopped | Tool Execs / Scripted | Status |",
            "| --- | --- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in b2["cases"]:
        status = "PASS" if row["passed"] else "MISS"
        lines.append(
            f"| `{row['case_id']}` | `{row['category']}` | {row['expect_intervention']} "
            f"| {row['warn_turn'] if row['warn_turn'] is not None else '-'} "
            f"| {row['hard_stopped']} | {row['tool_executions']}/{row['scripted_calls_total']} | **{status}** |"
        )

    lines.extend(
        [
            "",
            "## 3. B3 — Read-Only Tool Result Cache & Write Invalidation",
            "",
            f"- **Overall Cache Hit Rate**: `{b3['total_cache_hits']}/{b3['total_tool_calls']}` ({b3['overall_cache_hit_rate'] * 100:.1f}%) · **Stale Reads**: `{b3['total_stale_reads']}` (Safety: {b3['stale_safety_rate'] * 100:.1f}%)",
            "",
            "| Case ID | Category | Calls | Backend Execs | Cache Hits | Hit Rate | Stale Safe |",
            "| --- | --- | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for row in b3["cases"]:
        lines.append(f"| `{row['case_id']}` | `{row['category']}` | {row['total_calls']} | {row['backend_executions']} | {row['cache_hits']} | {row['cache_hit_rate'] * 100:.1f}% | {row['stale_safe']} |")

    lines.append("")
    return "\n".join(lines)
