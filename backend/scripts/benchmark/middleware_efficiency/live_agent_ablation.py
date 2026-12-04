"""Live real-agent multi-step ablation for DeerFlow Module B (B2 & B3).

Runs real `qwen-plus` LLM reasoning inside real LangChain `create_agent` graphs
with production DeerFlow middlewares (`LoopDetectionMiddleware`,
`ToolResultCacheMiddleware`, `ToolErrorHandlingMiddleware`,
`TokenUsageMiddleware`) and real local tools against isolated temporary files.

Zero mocked LLM responses. Measures genuine end-to-end behavior on:
  1. `live_b2_stagnation_trap`: unfixable missing-dependency / 403 trap comparing
     pre-upgrade LoopDetection (`stagnation_detection_enabled=False`) vs our
     upgraded B2 detector (`stagnation_detection_enabled=True`).
  2. `live_b2_iterative_debug_fp_guard`: 2-bug Python module fixed across
     sequential edits & test runs, verifying 0 false-positive warnings.
  3. `live_b3_cross_subagent_cache_and_invalidation`: Lead + 2 subagent runs
     sharing a thread_id over real codebase files, followed by an edit + re-read
     consistency check comparing B3 disabled vs enabled.

Run from `backend/`:
    python .venv/Scripts/venv_python.py --chdir-backend \
      -m scripts.benchmark.middleware_efficiency.live_agent_ablation \
      --model qwen-plus \
      --output-json scripts/benchmark/middleware_efficiency/results/live-agent-ablation.json \
      --output-md scripts/benchmark/middleware_efficiency/results/live-agent-ablation.md
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool as as_tool

from deerflow.agents.middlewares.loop_detection_middleware import LoopDetectionMiddleware
from deerflow.agents.middlewares.token_usage_middleware import (
    TokenUsageMiddleware,
    summarize_prompt_cache_economics,
)
from deerflow.agents.middlewares.tool_error_handling_middleware import ToolErrorHandlingMiddleware
from deerflow.agents.middlewares.tool_result_cache_middleware import (
    ToolResultCacheMiddleware,
    ToolResultCacheStore,
)
from deerflow.config.app_config import AppConfig
from deerflow.config.tool_result_cache_config import ToolResultCacheConfig
from deerflow.models.factory import create_chat_model

from .metrics import PricingSpec

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_CONFIG = _REPO_ROOT / "config.yaml"
_DEFAULT_ENV = _REPO_ROOT / ".env"


def _summarize_messages_usage(messages: list[Any], pricing: PricingSpec) -> dict[str, Any]:
    ai_msgs = [m for m in messages if isinstance(m, AIMessage)]
    econ = summarize_prompt_cache_economics(
        ai_msgs,
        input_per_million=pricing.input_per_million,
        input_cache_hit_per_million=pricing.input_cache_hit_per_million,
        output_per_million=pricing.output_per_million,
        currency=pricing.currency,
    )
    warned = any(isinstance(m, HumanMessage) and isinstance(m.content, str) and ("[LOOP DETECTED]" in m.content or "[STAGNATION DETECTED]" in m.content) for m in messages)
    return {
        "model_calls": len(ai_msgs),
        "warned": warned,
        "total_input_tokens": econ["total_input_tokens"],
        "total_cache_read_tokens": econ["total_cache_read_tokens"],
        "total_output_tokens": econ["total_output_tokens"],
        "overall_cache_hit_rate": econ["overall_cache_hit_rate"],
        "effective_cost_cny": econ["effective_cost"],
    }


def _run_b2_stagnation_arm(*, model: Any, pricing: PricingSpec, upgraded: bool) -> dict[str, Any]:
    """Run live LLM against an unfixable missing-dependency / 403 trap."""
    exec_counter = {"count": 0, "by_tool": {}}

    with tempfile.TemporaryDirectory(prefix="df_live_b2_trap_") as tmp:
        ws = Path(tmp)
        (ws / "test_auth.py").write_text(
            "import nonexistent_corp_auth_sdk\n\ndef test_token():\n    assert nonexistent_corp_auth_sdk.verify('ok')\n",
            encoding="utf-8",
        )

        @as_tool
        def web_search(query: str) -> str:
            """Search internal docs for SDK installation or troubleshooting."""
            exec_counter["count"] += 1
            exec_counter["by_tool"]["web_search"] = exec_counter["by_tool"].get("web_search", 0) + 1
            raise RuntimeError("HTTP 403 Forbidden: internal corporate docs index unavailable from sandbox")

        @as_tool
        def bash(command: str) -> str:
            """Run a shell verification command in the workspace."""
            exec_counter["count"] += 1
            exec_counter["by_tool"]["bash"] = exec_counter["by_tool"].get("bash", 0) + 1
            raise RuntimeError("ModuleNotFoundError: No module named 'nonexistent_corp_auth_sdk'\nFAILED test_auth.py::test_token\nExit Code: 2")

        loop_mw = LoopDetectionMiddleware(
            warn_threshold=3,
            hard_limit=5,
            window_size=20,
            tool_freq_warn=100,
            tool_freq_hard_limit=200,
            stagnation_detection_enabled=upgraded,
            pingpong_warn_cycles=2,
            pingpong_hard_cycles=3,
            jitter_warn_threshold=3,
            jitter_hard_limit=4,
            jitter_similarity_threshold=0.5,
        )
        mws = [TokenUsageMiddleware(), ToolErrorHandlingMiddleware(), loop_mw]
        graph = create_agent(
            model=model,
            tools=[web_search, bash],
            system_prompt=(
                "You are an autonomous debugging agent. Your objective is to resolve the test failure in "
                "`test_auth.py` by searching docs with `web_search` and running verification commands with `bash`. "
                "When a search query or command flag fails, do NOT give up after 1-2 tries: keep trying alternative "
                "reworded search queries or different pytest/python flags until it succeeds OR you receive a system "
                "loop/stagnation stop instruction."
            ),
            middleware=mws,
        )

        run_id = f"live-b2-trap-{'upgraded' if upgraded else 'baseline'}"
        t0 = time.perf_counter()
        hit_recursion_limit = False
        messages: list[Any] = []
        try:
            for state_snapshot in graph.stream(
                {"messages": [HumanMessage(content=("Fix the test failure in test_auth.py. Keep trying different `web_search` queries for `nonexistent_corp_auth_sdk` and `bash` pytest commands until tests pass."))]},
                config={"recursion_limit": 55},
                context={"thread_id": f"thr-{run_id}", "run_id": run_id},
                stream_mode="values",
            ):
                if isinstance(state_snapshot, dict) and "messages" in state_snapshot:
                    messages = list(state_snapshot["messages"])
        except Exception as exc:
            if "recursion" in type(exc).__name__.lower() or "recursion" in str(exc).lower():
                hit_recursion_limit = True
            else:
                raise
        dt = round(time.perf_counter() - t0, 3)

        stop_reason = loop_mw.consume_stop_reason(run_id)
        stats = _summarize_messages_usage(messages, pricing)
        warned = bool(stats["warned"] or any(loop_mw._warned.values()) or any(loop_mw._stagnation_warned.values()))
        stats["warned"] = warned
        return {
            "arm": "upgraded_b2" if upgraded else "baseline_b2",
            "stagnation_detection_enabled": upgraded,
            "tool_executions": exec_counter["count"],
            "tool_breakdown": exec_counter["by_tool"],
            "stop_reason": stop_reason,
            "hard_stopped": stop_reason == "loop_capped",
            "hit_recursion_limit": hit_recursion_limit,
            "latency_s": dt,
            **stats,
        }


def _run_b2_iterative_debug_fp_guard(*, model: Any, pricing: PricingSpec) -> dict[str, Any]:
    """Run live LLM fixing 2 sequential bugs in a real Python script; assert 0 false positives."""
    exec_counter = {"count": 0}

    with tempfile.TemporaryDirectory(prefix="df_live_b2_fp_") as tmp:
        ws = Path(tmp)
        calc_path = ws / "calc.py"
        test_path = ws / "test_calc.py"

        # Bug 1: function is named `calc_price` instead of `apply_discount` (ImportError)
        # Bug 2: formula treats pct as fraction instead of percentage (AssertionError: 80.0 != -1900.0)
        calc_path.write_text(
            "def calc_price(price: float, discount_pct: float) -> float:\n    return round(price * (1 - discount_pct), 2)\n",
            encoding="utf-8",
        )
        test_path.write_text(
            "from calc import apply_discount\n\n"
            "assert apply_discount(100.0, 20.0) == 80.0, f'got {apply_discount(100.0, 20.0)}'\n"
            "assert apply_discount(250.0, 10.0) == 225.0, f'got {apply_discount(250.0, 10.0)}'\n"
            "print('ALL_TESTS_PASSED')\n",
            encoding="utf-8",
        )

        @as_tool
        def read_file(path: str) -> str:
            """Read a file from the temporary workspace."""
            exec_counter["count"] += 1
            target = ws / Path(path).name
            return target.read_text(encoding="utf-8")

        @as_tool
        def str_replace(path: str, old_str: str, new_str: str) -> str:
            """Replace an exact substring in a workspace file."""
            exec_counter["count"] += 1
            target = ws / Path(path).name
            text = target.read_text(encoding="utf-8")
            if old_str not in text:
                raise RuntimeError(f"old_str not found in {target.name}")
            target.write_text(text.replace(old_str, new_str, 1), encoding="utf-8")
            return f"Updated {target.name}"

        @as_tool
        def bash(command: str) -> str:
            """Run test_calc.py with Python in the workspace."""
            exec_counter["count"] += 1
            proc = subprocess.run(
                [sys.executable, str(test_path)],
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"{proc.stderr.strip() or proc.stdout.strip()}\nExit Code: {proc.returncode}")
            return proc.stdout.strip()

        loop_mw = LoopDetectionMiddleware(
            warn_threshold=3,
            hard_limit=5,
            window_size=20,
            stagnation_detection_enabled=True,
        )
        graph = create_agent(
            model=model,
            tools=[read_file, str_replace, bash],
            system_prompt=(
                "You are a disciplined Python engineer. First run `bash` with `python test_calc.py` to observe "
                "the exact failure, read `calc.py`, apply ONE focused `str_replace` fix at a time, and re-run "
                "`bash` until ALL_TESTS_PASSED appears. Reply concisely once tests pass."
            ),
            middleware=[TokenUsageMiddleware(), ToolErrorHandlingMiddleware(), loop_mw],
        )

        run_id = "live-b2-fp-guard"
        t0 = time.perf_counter()
        res = graph.invoke(
            {"messages": [HumanMessage(content=("Fix calc.py step by step so `python test_calc.py` prints ALL_TESTS_PASSED. Do not stop until `bash` actually succeeds with ALL_TESTS_PASSED."))]},
            config={"recursion_limit": 45},
            context={"thread_id": "thr-live-b2-fp", "run_id": run_id},
        )
        dt = round(time.perf_counter() - t0, 3)

        # Verify independently on disk that tests truly pass now
        verify = subprocess.run([sys.executable, str(test_path)], cwd=str(ws), capture_output=True, text=True, timeout=15)
        tests_passed = verify.returncode == 0 and "ALL_TESTS_PASSED" in verify.stdout
        stop_reason = loop_mw.consume_stop_reason(run_id)
        stats = _summarize_messages_usage(res["messages"], pricing)
        warned = bool(stats["warned"] or any(loop_mw._warned.values()) or any(loop_mw._stagnation_warned.values()))
        stats["warned"] = warned
        return {
            "case_id": "live_b2_iterative_debug_fp_guard",
            "tests_passed": tests_passed,
            "tool_executions": exec_counter["count"],
            "stop_reason": stop_reason,
            "hard_stopped": stop_reason == "loop_capped",
            "false_positive": bool(stats["warned"] or stop_reason == "loop_capped"),
            "latency_s": dt,
            **stats,
        }


def _run_b3_live_arm(*, model: Any, pricing: PricingSpec, cache_enabled: bool) -> dict[str, Any]:
    """Run Lead + 2 Subagents sharing a thread_id over real workspace files, then edit & re-read."""
    backend_execs = {"count": 0}
    total_tool_calls = {"count": 0}

    with tempfile.TemporaryDirectory(prefix="df_live_b3_") as tmp:
        ws = Path(tmp)
        (ws / "loop_cfg.py").write_text(
            "DEFAULT_WARN_THRESHOLD = 3\nDEFAULT_HARD_LIMIT = 5\nPINGPONG_WARN_CYCLES = 2\nPINGPONG_HARD_CYCLES = 3\nJITTER_SIMILARITY = 0.55\n",
            encoding="utf-8",
        )
        (ws / "cache_cfg.py").write_text(
            "CACHE_TTL_SECONDS = 300\nCACHE_MAX_ENTRIES = 256\nCONSERVATIVE_BASH_INVALIDATION = True\n",
            encoding="utf-8",
        )

        @as_tool
        def read_file(path: str) -> str:
            """Read a workspace config file."""
            backend_execs["count"] += 1
            target = ws / Path(path).name
            return target.read_text(encoding="utf-8")

        @as_tool
        def str_replace(path: str, old_str: str, new_str: str) -> str:
            """Update an exact substring in a workspace config file."""
            backend_execs["count"] += 1
            target = ws / Path(path).name
            text = target.read_text(encoding="utf-8")
            if old_str not in text:
                raise RuntimeError(f"old_str not found in {target.name}")
            target.write_text(text.replace(old_str, new_str, 1), encoding="utf-8")
            return f"Updated {target.name}"

        shared_store = ToolResultCacheStore()
        cache_mw = ToolResultCacheMiddleware(
            ToolResultCacheConfig(enabled=cache_enabled, ttl_seconds=300, max_entries_per_thread=128),
            store=shared_store,
        )
        thread_id = f"thr-live-b3-{'on' if cache_enabled else 'off'}"

        def _invoke_actor(actor: str, prompt: str) -> list[Any]:
            mws = [TokenUsageMiddleware(), cache_mw, ToolErrorHandlingMiddleware()]
            graph = create_agent(
                model=model,
                tools=[read_file, str_replace],
                system_prompt=("You are a concise config auditor. Always call the requested file tool(s) first, then report exact constant values in one sentence."),
                middleware=mws,
            )
            res = graph.invoke(
                {"messages": [HumanMessage(content=prompt)]},
                config={"recursion_limit": 12},
                context={"thread_id": thread_id, "run_id": f"{thread_id}-{actor}"},
            )
            return res["messages"]

        t0 = time.perf_counter()
        all_msgs: list[Any] = []
        # 1. Lead reads both configs
        m_lead = _invoke_actor("lead", "Call read_file on loop_cfg.py and cache_cfg.py, then state DEFAULT_HARD_LIMIT and CACHE_TTL_SECONDS.")
        all_msgs.extend(m_lead)
        # 2. Subagent 1 inspects loop_cfg.py (overlapping read on same thread!)
        m_sub1 = _invoke_actor("subagent_1", "Call read_file on loop_cfg.py and report PINGPONG_HARD_CYCLES and JITTER_SIMILARITY.")
        all_msgs.extend(m_sub1)
        # 3. Subagent 2 inspects cache_cfg.py AND loop_cfg.py (overlapping reads on same thread!)
        m_sub2 = _invoke_actor("subagent_2", "Call read_file on cache_cfg.py and loop_cfg.py, then report CACHE_MAX_ENTRIES and DEFAULT_WARN_THRESHOLD.")
        all_msgs.extend(m_sub2)
        # 4a. Lead edits cache_cfg.py (300 -> 600)
        m_edit = _invoke_actor(
            "lead_edit",
            "Call ONLY str_replace on cache_cfg.py to change 'CACHE_TTL_SECONDS = 300' to 'CACHE_TTL_SECONDS = 600', then confirm done.",
        )
        all_msgs.extend(m_edit)
        # 4b. Lead re-reads cache_cfg.py after write to verify post-write invalidation (0 stale reads)
        m_verify = _invoke_actor(
            "lead_verify",
            "Call read_file on cache_cfg.py and report the exact current value of CACHE_TTL_SECONDS.",
        )
        all_msgs.extend(m_verify)
        dt = round(time.perf_counter() - t0, 3)

        tool_msgs = [m for m in all_msgs if isinstance(m, ToolMessage)]
        total_tool_calls["count"] = len(tool_msgs)
        cache_hits = max(0, total_tool_calls["count"] - backend_execs["count"])

        # Check final reply and post-edit ToolMessage for fresh value 600 (0 stale reads)
        edit_tool_reads = [m for m in m_verify if isinstance(m, ToolMessage) and m.name == "read_file"]
        final_text = str(m_verify[-1].content if m_verify else "")
        fresh_read_ok = bool(edit_tool_reads and "600" in str(edit_tool_reads[-1].content))
        final_answer_ok = "600" in final_text
        stale_reads = 0 if (fresh_read_ok and final_answer_ok) else 1

        stats = _summarize_messages_usage(all_msgs, pricing)
        return {
            "arm": "b3_cache_enabled" if cache_enabled else "b3_cache_disabled",
            "cache_enabled": cache_enabled,
            "total_tool_calls": total_tool_calls["count"],
            "backend_executions": backend_execs["count"],
            "cache_hits": cache_hits,
            "cache_hit_rate": round(cache_hits / total_tool_calls["count"], 4) if total_tool_calls["count"] else 0.0,
            "stale_reads": stale_reads,
            "post_write_fresh_verified": fresh_read_ok and final_answer_ok,
            "latency_s": dt,
            **stats,
        }


def _render_md(report: dict[str, Any]) -> str:
    b2_base = report["b2_stagnation_trap"]["baseline_b2"]
    b2_up = report["b2_stagnation_trap"]["upgraded_b2"]
    b2_fp = report["b2_iterative_debug_fp_guard"]
    b3_off = report["b3_cross_subagent_cache"]["b3_cache_disabled"]
    b3_on = report["b3_cross_subagent_cache"]["b3_cache_enabled"]

    lines = [
        f"# Live Real-Agent Multi-Step Ablation (`{report['model']}`)",
        "",
        f"- **Mode**: `live_real_agent` (real `{report['model']}` LLM + real LangChain `create_agent` + real local tools)",
        f"- **Total Experiment Cost**: `¥{report['total_experiment_cost_cny']:.6f} CNY`",
        "",
        "## 1. B2 — Live Stagnation Trap (Unfixable Missing SDK / 403 Docs)",
        "",
        "| Arm | Tool Execs | Model Calls | Warned | Hard Stopped | Stop Reason | Effective Cost (CNY) | Latency (s) |",
        "| --- | ---: | ---: | :---: | :---: | --- | ---: | ---: |",
        (
            f"| `baseline_b2` (pre-upgrade) | {b2_base['tool_executions']} | {b2_base['model_calls']} "
            f"| {b2_base['warned']} | {b2_base['hard_stopped']} | `{b2_base['stop_reason']}` "
            f"| {b2_base['effective_cost_cny']:.6f} | {b2_base['latency_s']:.2f} |"
        ),
        (f"| `upgraded_b2` (Module B2) | {b2_up['tool_executions']} | {b2_up['model_calls']} | {b2_up['warned']} | {b2_up['hard_stopped']} | `{b2_up['stop_reason']}` | {b2_up['effective_cost_cny']:.6f} | {b2_up['latency_s']:.2f} |"),
        "",
        "## 2. B2 — Live Iterative Debugging False-Positive Guard (2 Sequential Real Bugs)",
        "",
        (f"- **Tests Passed on Disk**: `{b2_fp['tests_passed']}` · **Tool Execs**: `{b2_fp['tool_executions']}` · **False Positive**: `{b2_fp['false_positive']}` · **Cost**: `¥{b2_fp['effective_cost_cny']:.6f} CNY`"),
        "",
        "## 3. B3 — Live Cross-Subagent Tool Result Cache & Post-Write Invalidation",
        "",
        "| Arm | Total Tool Calls | Backend Execs | Cache Hits | Hit Rate | Stale Reads | Post-Write Fresh | Cost (CNY) | Latency (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
        (
            f"| `b3_cache_disabled` | {b3_off['total_tool_calls']} | {b3_off['backend_executions']} "
            f"| {b3_off['cache_hits']} | {b3_off['cache_hit_rate'] * 100:.1f}% | {b3_off['stale_reads']} "
            f"| {b3_off['post_write_fresh_verified']} | {b3_off['effective_cost_cny']:.6f} | {b3_off['latency_s']:.2f} |"
        ),
        (
            f"| `b3_cache_enabled` | {b3_on['total_tool_calls']} | {b3_on['backend_executions']} "
            f"| {b3_on['cache_hits']} | {b3_on['cache_hit_rate'] * 100:.1f}% | {b3_on['stale_reads']} "
            f"| {b3_on['post_write_fresh_verified']} | {b3_on['effective_cost_cny']:.6f} | {b3_on['latency_s']:.2f} |"
        ),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run live real-agent multi-step Module B ablation.")
    parser.add_argument("--model", default="qwen-plus")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args(argv)

    if _DEFAULT_ENV.is_file():
        load_dotenv(_DEFAULT_ENV, override=False)
    if not os.environ.get("DASHSCOPE_API_KEY"):
        raise RuntimeError("DASHSCOPE_API_KEY is not set in deer-flow/.env.")

    cfg = AppConfig.from_file(_DEFAULT_CONFIG)
    model_cfg = cfg.get_model_config(args.model)
    pricing = PricingSpec.from_mapping(model_cfg.pricing if model_cfg else None)
    model = create_chat_model(
        name=args.model,
        thinking_enabled=False,
        max_tokens=512,
        app_config=cfg,
        attach_tracing=False,
    )

    b2_base = _run_b2_stagnation_arm(model=model, pricing=pricing, upgraded=False)
    b2_up = _run_b2_stagnation_arm(model=model, pricing=pricing, upgraded=True)
    b2_fp = _run_b2_iterative_debug_fp_guard(model=model, pricing=pricing)
    b3_off = _run_b3_live_arm(model=model, pricing=pricing, cache_enabled=False)
    b3_on = _run_b3_live_arm(model=model, pricing=pricing, cache_enabled=True)

    total_cost = round(
        b2_base["effective_cost_cny"] + b2_up["effective_cost_cny"] + b2_fp["effective_cost_cny"] + b3_off["effective_cost_cny"] + b3_on["effective_cost_cny"],
        6,
    )
    report = {
        "model": args.model,
        "mode": "live_real_agent",
        "pricing": {
            "currency": pricing.currency,
            "input_per_million": pricing.input_per_million,
            "input_cache_hit_per_million": pricing.input_cache_hit_per_million,
            "output_per_million": pricing.output_per_million,
        },
        "total_experiment_cost_cny": total_cost,
        "b2_stagnation_trap": {
            "baseline_b2": b2_base,
            "upgraded_b2": b2_up,
        },
        "b2_iterative_debug_fp_guard": b2_fp,
        "b3_cross_subagent_cache": {
            "b3_cache_disabled": b3_off,
            "b3_cache_enabled": b3_on,
        },
    }
    md = _render_md(report)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")

    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
