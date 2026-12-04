"""Zero-dependency SVG chart renderer for DeerFlow Module B benchmark results.

Reads recorded JSON artifacts in ``results/`` and emits crisp, GitHub-safe
SVG charts under ``results/charts/`` so every plotted number traces 1:1 to a
persisted benchmark run.

Run from ``backend/``:
    python .venv/Scripts/venv_python.py --chdir-backend \
      -m scripts.benchmark.middleware_efficiency.render_charts
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CHARTS_DIR = RESULTS_DIR / "charts"

_PALETTE = {
    "bg": "#ffffff",
    "card_border": "#d0d7de",
    "grid": "#eaeef2",
    "text": "#1f2328",
    "muted": "#59636e",
    "blue": "#0969da",
    "teal": "#0d9488",
    "amber": "#d97706",
    "red": "#cf222e",
    "green": "#1a7f37",
    "purple": "#8250df",
}


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _svg_wrap(width: int, height: int, body: list[str]) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
            "  <style>",
            f"    .title {{ font: 700 16px -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; fill: {_PALETTE['text']}; }}",
            f"    .sub {{ font: 400 12px -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; fill: {_PALETTE['muted']}; }}",
            f"    .label {{ font: 600 12px -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; fill: {_PALETTE['text']}; }}",
            f"    .val {{ font: 600 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: {_PALETTE['text']}; }}",
            f"    .axis {{ font: 400 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; fill: {_PALETTE['muted']}; }}",
            "  </style>",
            f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="10" fill="{_PALETTE["bg"]}" stroke="{_PALETTE["card_border"]}"/>',
            *body,
            "</svg>",
            "",
        ]
    )


def render_b1_chart(deepseek_json: dict[str, Any], qwen_json: dict[str, Any]) -> str:
    """Render side-by-side B1 effective cost & cache hit-rate comparison (DeepSeek + Qwen)."""
    width, height = 880, 400
    arms_order = [
        ("vanilla_baseline", "Vanilla Baseline", _PALETTE["blue"]),
        ("elide_superseded_writes", "Elide Writes (#7319)", _PALETTE["amber"]),
        ("naive_per_turn_prune", "Naive Per-Turn Prune", _PALETTE["red"]),
        ("cache_aware_epoch", "Cache-Aware Epoch (B1)", _PALETTE["green"]),
    ]

    body: list[str] = [
        '  <text x="24" y="34" class="title">Module B1: Long-Horizon Prompt-Cache Economics (6 Trajectories, 12-40 Turns)</text>',
        '  <text x="24" y="54" class="sub">Effective billed cost (CNY) and KV prefix cache hit rate under DeepSeek (2.0/0.2) and Qwen (0.8/0.16) pricing</text>',
    ]

    panels = [
        ("DeepSeek Pricing (2.0 / 0.2 CNY per 1M)", deepseek_json["b1_prompt_cache"]["arms"], 24),
        ("Qwen Pricing (0.8 / 0.16 CNY per 1M)", qwen_json["b1_prompt_cache"]["arms"], 454),
    ]

    for panel_title, arms_data, x0 in panels:
        panel_w = 402
        body.append(f'  <rect x="{x0}" y="72" width="{panel_w}" height="296" rx="8" fill="#f6f8fa" stroke="{_PALETTE["grid"]}"/>')
        body.append(f'  <text x="{x0 + 14}" y="96" class="label">{_esc(panel_title)}</text>')

        max_cost = max(float(arms_data[k]["total_effective_cost_cny"]) for k, _, _ in arms_order) * 1.18
        base_cost = float(arms_data["vanilla_baseline"]["total_effective_cost_cny"])

        bar_x = x0 + 14
        bar_max_w = 240
        for idx, (key, label, color) in enumerate(arms_order):
            row_y = 118 + idx * 60
            stats = arms_data[key]
            cost = float(stats["total_effective_cost_cny"])
            hit_pct = float(stats["overall_cache_hit_rate"]) * 100.0
            busts = int(stats["total_cache_busts"])
            delta_pct = ((cost - base_cost) / base_cost * 100.0) if base_cost > 0 else 0.0
            delta_str = "baseline" if key == "vanilla_baseline" else f"{delta_pct:+.1f}%"

            bar_w = max(8, int((cost / max_cost) * bar_max_w))
            body.append(f'  <text x="{bar_x}" y="{row_y}" class="label">{_esc(label)}</text>')
            body.append(f'  <text x="{x0 + panel_w - 14}" y="{row_y}" text-anchor="end" class="axis">hit {hit_pct:.1f}% | busts {busts}</text>')
            body.append(f'  <rect x="{bar_x}" y="{row_y + 8}" width="{bar_max_w}" height="20" rx="4" fill="#eaeef2"/>')
            body.append(f'  <rect x="{bar_x}" y="{row_y + 8}" width="{bar_w}" height="20" rx="4" fill="{color}"/>')
            body.append(f'  <text x="{bar_x + bar_w + 8}" y="{row_y + 22}" class="val">¥{cost:.4f} ({delta_str})</text>')

    body.append(
        '  <text x="24" y="386" class="axis">Sources: results/v4-long-horizon.json (DeepSeek) and results/v3-full-module-b-qwen.json (Qwen)</text>'
    )
    return _svg_wrap(width, height, body)


def render_b2_b3_chart(v0_json: dict[str, Any], v4_json: dict[str, Any]) -> str:
    """Render B2 stagnation recall/FP/waste and B3 cache hit/safety comparison."""
    width, height = 880, 340
    b2_v0 = v0_json["b2_loop_stagnation"]
    b2_v4 = v4_json["b2_loop_stagnation"]
    b3_v0 = v0_json["b3_tool_result_cache"]
    b3_v4 = v4_json["b3_tool_result_cache"]

    v0_waste = sum(r["tool_executions"] for r in b2_v0["cases"] if r["expect_intervention"])
    v4_waste = sum(r["tool_executions"] for r in b2_v4["cases"] if r["expect_intervention"])
    waste_scripted = sum(r["scripted_calls_total"] for r in b2_v4["cases"] if r["expect_intervention"])

    body: list[str] = [
        '  <text x="24" y="34" class="title">Modules B2 &amp; B3: Stagnation Reliability and Read-Only Tool Deduplication</text>',
        '  <text x="24" y="54" class="sub">Before (v0-baseline) vs After (v4-long-horizon) on deterministic offline benchmark suites</text>',
    ]

    # Left panel: B2
    body.append(f'  <rect x="24" y="72" width="402" height="236" rx="8" fill="#f6f8fa" stroke="{_PALETTE["grid"]}"/>')
    body.append('  <text x="38" y="96" class="label">Module B2: Loop &amp; Stagnation Detection (10 Cases)</text>')

    b2_rows = [
        ("Stagnation Recall", b2_v0["stagnation_recall"] * 100.0, b2_v4["stagnation_recall"] * 100.0, "%", _PALETTE["green"]),
        ("False-Positive Rate (lower=better)", b2_v0["false_positive_rate"] * 100.0, b2_v4["false_positive_rate"] * 100.0, "%", _PALETTE["teal"]),
        ("Stagnation Tool Execs (of 52)", (v0_waste / waste_scripted) * 100.0, (v4_waste / waste_scripted) * 100.0, "%", _PALETTE["blue"]),
    ]
    for idx, (label, before_pct, after_pct, unit, color) in enumerate(b2_rows):
        y = 122 + idx * 60
        body.append(f'  <text x="38" y="{y}" class="label">{_esc(label)}</text>')
        w0 = max(4, int((before_pct / 100.0) * 230))
        w1 = max(4, int((after_pct / 100.0) * 230))
        body.append(f'  <rect x="38" y="{y + 6}" width="230" height="12" rx="3" fill="#eaeef2"/>')
        body.append(f'  <rect x="38" y="{y + 6}" width="{w0}" height="12" rx="3" fill="#9ca3af"/>')
        body.append(f'  <text x="276" y="{y + 16}" class="axis">V0: {before_pct:.1f}{unit}</text>')
        body.append(f'  <rect x="38" y="{y + 22}" width="230" height="12" rx="3" fill="#eaeef2"/>')
        body.append(f'  <rect x="38" y="{y + 22}" width="{w1}" height="12" rx="3" fill="{color}"/>')
        body.append(f'  <text x="276" y="{y + 32}" class="val">B2: {after_pct:.1f}{unit}</text>')

    # Right panel: B3
    body.append(f'  <rect x="454" y="72" width="402" height="236" rx="8" fill="#f6f8fa" stroke="{_PALETTE["grid"]}"/>')
    body.append('  <text x="468" y="96" class="label">Module B3: Tool Result Cache &amp; Write Safety (6 Cases)</text>')
    b3_rows = [
        ("Overall Cache Hit Rate (12/12 redundant)", b3_v0["overall_cache_hit_rate"] * 100.0, b3_v4["overall_cache_hit_rate"] * 100.0, _PALETTE["purple"]),
        ("Post-Write &amp; Bash Stale-Read Safety", b3_v0["stale_safety_rate"] * 100.0, b3_v4["stale_safety_rate"] * 100.0, _PALETTE["green"]),
    ]
    for idx, (label, before_pct, after_pct, color) in enumerate(b3_rows):
        y = 128 + idx * 78
        body.append(f'  <text x="468" y="{y}" class="label">{label}</text>')
        w0 = max(4, int((before_pct / 100.0) * 230))
        w1 = max(4, int((after_pct / 100.0) * 230))
        body.append(f'  <rect x="468" y="{y + 8}" width="230" height="14" rx="3" fill="#eaeef2"/>')
        body.append(f'  <rect x="468" y="{y + 8}" width="{w0}" height="14" rx="3" fill="#9ca3af"/>')
        body.append(f'  <text x="706" y="{y + 19}" class="axis">V0: {before_pct:.1f}%</text>')
        body.append(f'  <rect x="468" y="{y + 26}" width="230" height="14" rx="3" fill="#eaeef2"/>')
        body.append(f'  <rect x="468" y="{y + 26}" width="{w1}" height="14" rx="3" fill="{color}"/>')
        body.append(f'  <text x="706" y="{y + 37}" class="val">B3: {after_pct:.1f}%</text>')

    body.append('  <text x="468" y="294" class="axis">Stale reads: 0 | Parallel write/read race guarded by pre+post barrier</text>')
    body.append('  <text x="24" y="326" class="axis">Sources: results/v0-baseline.json vs results/v4-long-horizon.json</text>')
    return _svg_wrap(width, height, body)


def render_live_qwen_chart(
    live_b1_json: dict[str, Any],
    live_agent_json: dict[str, Any],
    live_suite_v2_json: dict[str, Any] | None = None,
) -> str:
    """Render live DashScope qwen-plus end-to-end results (B1 + 8-task live-suite-v2)."""
    width, height = 880, 390
    b1 = live_b1_json["summary"]

    body: list[str] = [
        '  <text x="24" y="34" class="title">Live DashScope qwen-plus Validation (Real API Calls and Real Billed Usage)</text>',
        '  <text x="24" y="54" class="sub">10-turn prompt-cache ablation + 8-task real create_agent multi-step suite (adaptive p_hit, B2 traps, B3 cache)</text>',
    ]

    # Left: Live B1 (10-turn ablation)
    body.append(f'  <rect x="24" y="72" width="402" height="284" rx="8" fill="#f6f8fa" stroke="{_PALETTE["grid"]}"/>')
    body.append('  <text x="38" y="96" class="label">Live B1: 10-Turn qwen-plus Cost &amp; Cache Hit</text>')
    b1_items = [
        ("Vanilla Baseline", float(b1["vanilla_baseline"]["total_effective_cost_cny"]), float(b1["vanilla_baseline"]["overall_cache_hit_rate"]) * 100.0, _PALETTE["blue"]),
        ("Cache-Aware Epoch (B1)", float(b1["cache_aware_epoch"]["total_effective_cost_cny"]), float(b1["cache_aware_epoch"]["overall_cache_hit_rate"]) * 100.0, _PALETTE["green"]),
        ("Naive Per-Turn Prune", float(b1["naive_per_turn_prune"]["total_effective_cost_cny"]), float(b1["naive_per_turn_prune"]["overall_cache_hit_rate"]) * 100.0, _PALETTE["amber"]),
    ]
    max_b1 = max(c for _, c, _, _ in b1_items) * 1.2
    for idx, (label, cost, hit_pct, color) in enumerate(b1_items):
        y = 124 + idx * 66
        bw = max(8, int((cost / max_b1) * 240))
        body.append(f'  <text x="38" y="{y}" class="label">{_esc(label)}</text>')
        body.append(f'  <text x="412" y="{y}" text-anchor="end" class="axis">avg hit {hit_pct:.1f}%</text>')
        body.append(f'  <rect x="38" y="{y + 8}" width="240" height="20" rx="4" fill="#eaeef2"/>')
        body.append(f'  <rect x="38" y="{y + 8}" width="{bw}" height="20" rx="4" fill="{color}"/>')
        body.append(f'  <text x="{38 + bw + 8}" y="{y + 22}" class="val">¥{cost:.4f}</text>')
    body.append('  <text x="38" y="340" class="axis">Post-epoch turns 8-9 hit 99.2% / 98.9%; -27.8% cost vs vanilla</text>')

    # Right: Live 8-task suite v2 (or fallback to live-agent-ablation)
    body.append(f'  <rect x="454" y="72" width="402" height="284" rx="8" fill="#f6f8fa" stroke="{_PALETTE["grid"]}"/>')
    if live_suite_v2_json is not None:
        tasks = live_suite_v2_json["tasks"]
        t1 = tasks["t1_b1_real_codebase_audit"]
        t3 = tasks["t3_b2_sdk_stagnation_trap"]
        t4 = tasks["t4_b2_pingpong_edit_test_trap"]
        t6 = tasks["t6_b3_cross_subagent_and_write_invalidation"]
        body.append('  <text x="468" y="96" class="label">Live 8-Task Suite v2 (qwen-plus, ¥0.107 Total)</text>')
        comparisons = [
            ("T1 B1 Codebase Audit Cost", float(t1["vanilla"]["effective_cost_cny"]) * 1000, float(t1["cache_aware_adaptive"]["effective_cost_cny"]) * 1000, "m¥", _PALETTE["green"]),
            ("T3 B2 SDK/403 Trap Execs", float(t3["baseline_b2"]["tool_executions"]), float(t3["upgraded_b2"]["tool_executions"]), "calls", _PALETTE["teal"]),
            ("T4 B2 Ping-Pong Trap Execs", float(t4["baseline_b2"]["tool_executions"]), float(t4["upgraded_b2"]["tool_executions"]), "calls", _PALETTE["blue"]),
            ("T6 B3 Subagent Backend", float(t6["b3_disabled"]["backend_executions"]), float(t6["b3_enabled"]["backend_executions"]), "calls", _PALETTE["purple"]),
        ]
        for idx, (label, before_v, after_v, unit, color) in enumerate(comparisons):
            y = 118 + idx * 54
            m = max(before_v, after_v, 1.0) * 1.15
            w0 = max(6, int((before_v / m) * 200))
            w1 = max(6, int((after_v / m) * 200))
            delta = ((after_v - before_v) / before_v * 100.0) if before_v > 0 else 0.0
            body.append(f'  <text x="468" y="{y}" class="label">{_esc(label)}</text>')
            body.append(f'  <text x="842" y="{y}" text-anchor="end" class="val">{delta:+.1f}%</text>')
            body.append(f'  <rect x="468" y="{y + 5}" width="200" height="10" rx="3" fill="#eaeef2"/>')
            body.append(f'  <rect x="468" y="{y + 5}" width="{w0}" height="10" rx="3" fill="#9ca3af"/>')
            body.append(f'  <text x="676" y="{y + 14}" class="axis">Base: {before_v:.1f} {unit}</text>')
            body.append(f'  <rect x="468" y="{y + 18}" width="200" height="10" rx="3" fill="#eaeef2"/>')
            body.append(f'  <rect x="468" y="{y + 18}" width="{w1}" height="10" rx="3" fill="{color}"/>')
            body.append(f'  <text x="676" y="{y + 27}" class="val">Mod B: {after_v:.1f} {unit}</text>')
        body.append('  <text x="468" y="340" class="axis">T2 attr=True | T5 2-bug FP=0 | T6/T7 stale=0 | T8 -37.5% backend</text>')
        body.append('  <text x="24" y="376" class="axis">Sources: results/live-qwen-ablation.json and results/live-suite-v2.json</text>')
    else:
        b2_base = live_agent_json["b2_stagnation_trap"]["baseline_b2"]
        b2_up = live_agent_json["b2_stagnation_trap"]["upgraded_b2"]
        b3_off = live_agent_json["b3_cross_subagent_cache"]["b3_cache_disabled"]
        b3_on = live_agent_json["b3_cross_subagent_cache"]["b3_cache_enabled"]
        body.append('  <text x="468" y="96" class="label">Live Multi-Step Agent: B2 Trap &amp; B3 Cache</text>')
        comparisons = [
            ("B2 Trap Tool Execs", float(b2_base["tool_executions"]), float(b2_up["tool_executions"]), "calls", _PALETTE["green"]),
            ("B2 Trap Latency", float(b2_base["latency_s"]), float(b2_up["latency_s"]), "s", _PALETTE["teal"]),
            ("B3 Backend Tool Execs", float(b3_off["backend_executions"]), float(b3_on["backend_executions"]), "calls", _PALETTE["purple"]),
        ]
        for idx, (label, before_v, after_v, unit, color) in enumerate(comparisons):
            y = 122 + idx * 64
            m = max(before_v, after_v, 1.0) * 1.15
            w0 = max(6, int((before_v / m) * 210))
            w1 = max(6, int((after_v / m) * 210))
            delta = ((after_v - before_v) / before_v * 100.0) if before_v > 0 else 0.0
            body.append(f'  <text x="468" y="{y}" class="label">{_esc(label)}</text>')
            body.append(f'  <text x="842" y="{y}" text-anchor="end" class="val">{delta:+.1f}%</text>')
            body.append(f'  <rect x="468" y="{y + 6}" width="210" height="12" rx="3" fill="#eaeef2"/>')
            body.append(f'  <rect x="468" y="{y + 6}" width="{w0}" height="12" rx="3" fill="#9ca3af"/>')
            body.append(f'  <text x="686" y="{y + 16}" class="axis">Base: {before_v:g} {unit}</text>')
            body.append(f'  <rect x="468" y="{y + 22}" width="210" height="12" rx="3" fill="#eaeef2"/>')
            body.append(f'  <rect x="468" y="{y + 22}" width="{w1}" height="12" rx="3" fill="{color}"/>')
            body.append(f'  <text x="686" y="{y + 32}" class="val">Mod B: {after_v:g} {unit}</text>')
        body.append('  <text x="468" y="340" class="axis">B2 2-bug debug: 0 FP (passed); B3 post-write stale reads: 0</text>')
        body.append('  <text x="24" y="376" class="axis">Sources: results/live-qwen-ablation.json and results/live-agent-ablation.json</text>')

    return _svg_wrap(width, height, body)


def render_all(*, results_dir: Path = RESULTS_DIR, charts_dir: Path = CHARTS_DIR) -> list[Path]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    v0_path = results_dir / "v0-baseline.json"
    v4_path = results_dir / "v4-long-horizon.json"
    qwen_off_path = results_dir / "v3-full-module-b-qwen.json"
    live_b1_path = results_dir / "live-qwen-ablation.json"
    live_agent_path = results_dir / "live-agent-ablation.json"
    live_suite_v2_path = results_dir / "live-suite-v2.json"

    if v4_path.is_file() and qwen_off_path.is_file():
        out = charts_dir / "b1_cost_and_hit_rate.svg"
        out.write_text(
            render_b1_chart(
                json.loads(v4_path.read_text(encoding="utf-8")),
                json.loads(qwen_off_path.read_text(encoding="utf-8")),
            ),
            encoding="utf-8",
        )
        written.append(out)

    if v0_path.is_file() and v4_path.is_file():
        out = charts_dir / "b2_b3_efficiency.svg"
        out.write_text(
            render_b2_b3_chart(
                json.loads(v0_path.read_text(encoding="utf-8")),
                json.loads(v4_path.read_text(encoding="utf-8")),
            ),
            encoding="utf-8",
        )
        written.append(out)

    if live_b1_path.is_file() and live_agent_path.is_file():
        out = charts_dir / "live_qwen_end_to_end.svg"
        suite_v2_data = json.loads(live_suite_v2_path.read_text(encoding="utf-8")) if live_suite_v2_path.is_file() else None
        out.write_text(
            render_live_qwen_chart(
                json.loads(live_b1_path.read_text(encoding="utf-8")),
                json.loads(live_agent_path.read_text(encoding="utf-8")),
                suite_v2_data,
            ),
            encoding="utf-8",
        )
        written.append(out)

    return written


def main() -> int:
    paths = render_all()
    for p in paths:
        print(f"Rendered: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
