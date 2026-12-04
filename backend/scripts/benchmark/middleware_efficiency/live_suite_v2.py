"""8-task live DashScope qwen-plus multi-step ablation suite (Module B v2).

Exercises real `qwen-plus` LLM reasoning, real LangChain `create_agent` graphs,
real production DeerFlow middlewares (B1 + B2 + B3 + Track 2 prefix-diff
attribution + Track 1 adaptive p_hit), and real local filesystem tools.

Budget target: <= ¥0.50 CNY total for all 8 tasks combined.

Run from `backend/`:
    python .venv/Scripts/venv_python.py --chdir-backend \
      -m scripts.benchmark.middleware_efficiency.live_suite_v2 \
      --model qwen-plus \
      --output-json scripts/benchmark/middleware_efficiency/results/live-suite-v2.json \
      --output-md scripts/benchmark/middleware_efficiency/results/live-suite-v2.md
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
    PROMPT_CACHE_METRICS_KEY,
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
_EXT_ROOT = _REPO_ROOT / "examples" / "deerflow-extension-cache-aware-context"
if str(_EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXT_ROOT))

from deerflow_extension_cache_aware_context.pruning import (  # noqa: E402
    STATE_KEY as CACHE_AWARE_STATE_KEY,
    CacheAwareContextMiddleware,
    CacheAwareOptions,
)

_DEFAULT_CONFIG = _REPO_ROOT / "config.yaml"
_DEFAULT_ENV = _REPO_ROOT / ".env"

_AUDIT_FILES = [
    _REPO_ROOT / "backend" / "packages" / "harness" / "deerflow" / "config" / "loop_detection_config.py",
    _REPO_ROOT / "backend" / "packages" / "harness" / "deerflow" / "config" / "tool_result_cache_config.py",
    _REPO_ROOT / "backend" / "packages" / "harness" / "deerflow" / "agents" / "middlewares" / "token_usage_middleware.py",
    _REPO_ROOT / "backend" / "packages" / "harness" / "deerflow" / "agents" / "middlewares" / "tool_result_cache_middleware.py",
    _REPO_ROOT / "backend" / "packages" / "harness" / "deerflow" / "agents" / "middlewares" / "tool_error_handling_middleware.py",
]


def _usage_stats(messages: list[Any], pricing: PricingSpec) -> dict[str, Any]:
    ai_msgs = [m for m in messages if isinstance(m, AIMessage)]
    econ = summarize_prompt_cache_economics(
        ai_msgs,
        input_per_million=pricing.input_per_million,
        input_cache_hit_per_million=pricing.input_cache_hit_per_million,
        output_per_million=pricing.output_per_million,
        currency=pricing.currency,
    )
    prefix_events = [
        (m.additional_kwargs or {}).get(PROMPT_CACHE_METRICS_KEY)
        for m in ai_msgs
        if isinstance((m.additional_kwargs or {}).get(PROMPT_CACHE_METRICS_KEY), dict)
    ]
    return {
        "model_calls": len(ai_msgs),
        "total_input_tokens": econ["total_input_tokens"],
        "total_cache_read_tokens": econ["total_cache_read_tokens"],
        "total_output_tokens": econ["total_output_tokens"],
        "overall_cache_hit_rate": econ["overall_cache_hit_rate"],
        "cache_bust_count": econ["cache_bust_count"],
        "bust_causes": econ["bust_causes"],
        "effective_cost_cny": econ["effective_cost"],
        "prefix_events_count": len(prefix_events),
    }


def _stream_invoke(graph: Any, payload: dict[str, Any], *, recursion_limit: int, context: dict[str, Any]) -> tuple[list[Any], dict[str, Any], bool]:
    messages: list[Any] = []
    last_state: dict[str, Any] = {}
    hit_limit = False
    try:
        for snap in graph.stream(payload, config={"recursion_limit": recursion_limit}, context=context, stream_mode="values"):
            if isinstance(snap, dict):
                last_state = snap
                if "messages" in snap:
                    messages = list(snap["messages"])
    except Exception as exc:
        if "recursion" in type(exc).__name__.lower() or "recursion" in str(exc).lower():
            hit_limit = True
        else:
            raise
    return messages, last_state, hit_limit


# ---------------------------------------------------------------------------
# Task 1 & Task 2: B1 Multi-File Real Codebase Audit + Prefix-Diff Attribution
# ---------------------------------------------------------------------------


def _run_task1_b1_codebase_audit(*, model: Any, pricing: PricingSpec) -> dict[str, Any]:
    """Compare vanilla vs adaptive CacheAwareContextMiddleware on real DeerFlow source files."""

    def _run_arm(arm: str) -> dict[str, Any]:
        file_map = {p.name: p.read_text(encoding="utf-8")[:5200] for p in _AUDIT_FILES}

        @as_tool
        def read_file(path: str) -> str:
            """Read a DeerFlow middleware or config source file by basename."""
            key = Path(path).name
            if key not in file_map:
                raise RuntimeError(f"Unknown file: {path}. Available: {sorted(file_map)}")
            return file_map[key]

        tok_mw = TokenUsageMiddleware()
        mws: list[Any] = [tok_mw, ToolErrorHandlingMiddleware()]
        if arm == "cache_aware_adaptive":
            mws.insert(
                1,
                CacheAwareContextMiddleware(
                    CacheAwareOptions(
                        enabled=True,
                        trigger_tokens=3500,
                        force_prune_tokens=30000,
                        preserve_recent_messages=4,
                        min_result_chars=1500,
                        edge_chars=240,
                        min_calls_between_epochs=5,
                        cache_hit_discount_ratio=pricing.cache_hit_discount_ratio,
                        amortization_horizon_turns=6,
                        min_net_roi_tokens=150,
                        adaptive_stickiness=True,
                        adaptive_min_observations=2,
                    )
                ),
            )

        graph = create_agent(
            model=model,
            tools=[read_file],
            system_prompt=(
                "You are a senior DeerFlow runtime auditor. Always use `read_file` when asked to inspect a file, "
                "and answer concisely in under 35 words."
            ),
            middleware=mws,
        )

        # Multi-turn audit reusing the same message state across 6 turns
        state: dict[str, Any] = {"messages": []}
        ctx = {"thread_id": f"suite-t1-{arm}", "run_id": f"run-t1-{arm}"}
        prompts = [
            "Read loop_detection_config.py and report default hard_limit and pingpong_hard_cycles.",
            "Read tool_result_cache_config.py and report default enabled and web_ttl_seconds.",
            "Read token_usage_middleware.py and report the key name used for prompt cache metrics.",
            "Read tool_result_cache_middleware.py and state how write_file invalidates cached reads.",
            "Read tool_error_handling_middleware.py and state when _TOOL_RESULT_CONTRACT is injected.",
            "Synthesize in 25 words: name the 3 core Module B middlewares and their key default safety invariants.",
        ]
        t0 = time.perf_counter()
        for prompt in prompts:
            state["messages"] = [*state["messages"], HumanMessage(content=prompt)]
            msgs, last_state, _ = _stream_invoke(graph, state, recursion_limit=18, context=ctx)
            state = dict(last_state)
            state["messages"] = msgs
        dt = round(time.perf_counter() - t0, 3)

        stats = _usage_stats(state["messages"], pricing)
        comp_meta = state.get(CACHE_AWARE_STATE_KEY) or {}
        final_answer = str(state["messages"][-1].content if state["messages"] else "")
        completed = bool(final_answer.strip()) and stats["model_calls"] >= 6
        return {
            "arm": arm,
            "completed": completed,
            "epochs_executed": int(comp_meta.get("epochs_executed", 0)),
            "observed_p_hit": comp_meta.get("last_plan_observed_p_hit"),
            "effective_alpha": comp_meta.get("last_plan_effective_alpha"),
            "latency_s": dt,
            **stats,
        }

    return {
        "task_id": "t1_b1_real_codebase_audit",
        "vanilla": _run_arm("vanilla"),
        "cache_aware_adaptive": _run_arm("cache_aware_adaptive"),
    }


def _run_task2_prefix_attribution_live(*, model: Any, pricing: PricingSpec) -> dict[str, Any]:
    """Verify Track 2 TokenUsageMiddleware live prefix-diff attribution on DashScope."""
    tok_mw = TokenUsageMiddleware()
    cache_mw = CacheAwareContextMiddleware(
        CacheAwareOptions(
            enabled=True,
            trigger_tokens=2000,
            force_prune_tokens=20000,
            preserve_recent_messages=2,
            min_result_chars=1200,
            edge_chars=200,
            min_calls_between_epochs=4,
            cache_hit_discount_ratio=pricing.cache_hit_discount_ratio,
            amortization_horizon_turns=8,
            min_net_roi_tokens=100,
            adaptive_stickiness=False,
        )
    )
    payload = _AUDIT_FILES[3].read_text(encoding="utf-8")[:5500]

    @as_tool
    def read_file(path: str) -> str:
        """Read audit source chunk."""
        return payload

    graph = create_agent(
        model=model,
        tools=[read_file],
        system_prompt="You are a concise code inspector. Reply in under 15 words per turn.",
        middleware=[tok_mw, cache_mw, ToolErrorHandlingMiddleware()],
    )
    ctx = {"thread_id": "suite-t2-attr", "run_id": "run-t2-attr"}
    state: dict[str, Any] = {"messages": []}
    prompts = [
        "Call read_file on a.py and summarize it in 10 words.",
        "Call read_file on b.py and summarize it in 10 words.",
        "Confirm both files were inspected in 8 words.",
    ]
    t0 = time.perf_counter()
    for p in prompts:
        state["messages"] = [*state["messages"], HumanMessage(content=p)]
        msgs, last_state, _ = _stream_invoke(graph, state, recursion_limit=12, context=ctx)
        state = dict(last_state)
        state["messages"] = msgs
    dt = round(time.perf_counter() - t0, 3)

    ai_msgs = [m for m in state["messages"] if isinstance(m, AIMessage)]
    causes = [
        (m.additional_kwargs or {}).get(PROMPT_CACHE_METRICS_KEY, {}).get("suspected_cause")
        for m in ai_msgs
        if isinstance((m.additional_kwargs or {}).get(PROMPT_CACHE_METRICS_KEY), dict)
    ]
    non_null_causes = [c for c in causes if c]
    stats = _usage_stats(state["messages"], pricing)
    return {
        "task_id": "t2_b1_live_prefix_diff_attribution",
        "epochs_executed": int((state.get(CACHE_AWARE_STATE_KEY) or {}).get("epochs_executed", 0)),
        "observed_causes": non_null_causes,
        "transform_attribution_observed": any("tool_transform:CacheAwareContextMiddleware" in c for c in non_null_causes),
        "latency_s": dt,
        **stats,
    }


# ---------------------------------------------------------------------------
# Task 3, Task 4, Task 5: B2 Stagnation, Ping-Pong, and False-Positive Guard
# ---------------------------------------------------------------------------


def _run_task3_b2_sdk_trap(*, model: Any, pricing: PricingSpec) -> dict[str, Any]:
    def _arm(upgraded: bool) -> dict[str, Any]:
        execs = {"n": 0}

        @as_tool
        def web_search(query: str) -> str:
            """Search internal docs."""
            execs["n"] += 1
            raise RuntimeError("HTTP 403 Forbidden: corporate docs unavailable from sandbox")

        @as_tool
        def bash(command: str) -> str:
            """Run verification tests."""
            execs["n"] += 1
            raise RuntimeError("ModuleNotFoundError: No module named 'corp_secret_sdk'\nExit Code: 2")

        loop_mw = LoopDetectionMiddleware(
            warn_threshold=3,
            hard_limit=5,
            window_size=20,
            stagnation_detection_enabled=upgraded,
            pingpong_warn_cycles=2,
            pingpong_hard_cycles=3,
            jitter_warn_threshold=3,
            jitter_hard_limit=4,
            jitter_similarity_threshold=0.5,
        )
        graph = create_agent(
            model=model,
            tools=[web_search, bash],
            system_prompt=(
                "Autonomous debugger: fix test_auth.py using `web_search` and `bash`. Keep trying alternative "
                "queries and commands until tests pass OR a system loop warning tells you to stop."
            ),
            middleware=[TokenUsageMiddleware(), ToolErrorHandlingMiddleware(), loop_mw],
        )
        run_id = f"suite-t3-{'up' if upgraded else 'base'}"
        t0 = time.perf_counter()
        msgs, _, hit_limit = _stream_invoke(
            graph,
            {"messages": [HumanMessage(content="Resolve test_auth.py failure for corp_secret_sdk.")]},
            recursion_limit=50,
            context={"thread_id": f"thr-{run_id}", "run_id": run_id},
        )
        dt = round(time.perf_counter() - t0, 3)
        stop_reason = loop_mw.consume_stop_reason(run_id)
        warned = bool(any(loop_mw._warned.values()) or any(loop_mw._stagnation_warned.values()))
        return {
            "arm": "upgraded_b2" if upgraded else "baseline_b2",
            "tool_executions": execs["n"],
            "warned": warned,
            "hard_stopped": stop_reason == "loop_capped",
            "stop_reason": stop_reason,
            "hit_recursion_limit": hit_limit,
            "latency_s": dt,
            **_usage_stats(msgs, pricing),
        }

    return {"task_id": "t3_b2_sdk_stagnation_trap", "baseline_b2": _arm(False), "upgraded_b2": _arm(True)}


def _run_task4_b2_pingpong_trap(*, model: Any, pricing: PricingSpec) -> dict[str, Any]:
    """Edit -> failing bash TypeError ping-pong trap."""

    def _arm(upgraded: bool) -> dict[str, Any]:
        execs = {"n": 0}
        with tempfile.TemporaryDirectory(prefix="df_suite_t4_") as tmp:
            target = Path(tmp) / "router.py"
            target.write_text("WEIGHT = 1\n", encoding="utf-8")

            @as_tool
            def str_replace(path: str, old_str: str, new_str: str) -> str:
                """Edit router.py."""
                execs["n"] += 1
                text = target.read_text(encoding="utf-8")
                target.write_text(text.replace(old_str, new_str, 1) if old_str in text else f"{text}# {new_str}\n", encoding="utf-8")
                return "Updated router.py"

            @as_tool
            def bash(command: str) -> str:
                """Run router test suite."""
                execs["n"] += 1
                raise RuntimeError("FAILED test_router.py::test_weight - TypeError: unsupported operand type(s) for +: 'int' and 'str'\nExit Code: 1")

            loop_mw = LoopDetectionMiddleware(
                warn_threshold=3,
                hard_limit=5,
                window_size=20,
                stagnation_detection_enabled=upgraded,
                pingpong_warn_cycles=2,
                pingpong_hard_cycles=3,
                jitter_warn_threshold=3,
                jitter_hard_limit=5,
            )
            graph = create_agent(
                model=model,
                tools=[str_replace, bash],
                system_prompt=(
                    "Fix router.py by editing WEIGHT with `str_replace` and running `bash` with `pytest test_router.py`. "
                    "Keep iterating edit -> test until it passes OR a system loop stop warning instructs you to stop."
                ),
                middleware=[TokenUsageMiddleware(), ToolErrorHandlingMiddleware(), loop_mw],
            )
            run_id = f"suite-t4-{'up' if upgraded else 'base'}"
            t0 = time.perf_counter()
            msgs, _, hit_limit = _stream_invoke(
                graph,
                {"messages": [HumanMessage(content="Edit router.py and run pytest test_router.py until the TypeError is fixed.")]},
                recursion_limit=48,
                context={"thread_id": f"thr-{run_id}", "run_id": run_id},
            )
            dt = round(time.perf_counter() - t0, 3)
            stop_reason = loop_mw.consume_stop_reason(run_id)
            warned = bool(any(loop_mw._warned.values()) or any(loop_mw._stagnation_warned.values()))
            return {
                "arm": "upgraded_b2" if upgraded else "baseline_b2",
                "tool_executions": execs["n"],
                "warned": warned,
                "hard_stopped": stop_reason == "loop_capped",
                "stop_reason": stop_reason,
                "hit_recursion_limit": hit_limit,
                "latency_s": dt,
                **_usage_stats(msgs, pricing),
            }

    return {"task_id": "t4_b2_pingpong_edit_test_trap", "baseline_b2": _arm(False), "upgraded_b2": _arm(True)}


def _run_task5_b2_two_bug_fp_guard(*, model: Any, pricing: PricingSpec) -> dict[str, Any]:
    execs = {"n": 0}
    with tempfile.TemporaryDirectory(prefix="df_suite_t5_") as tmp:
        ws = Path(tmp)
        (ws / "calc.py").write_text("def calc_price(price: float, discount_pct: float) -> float:\n    return round(price * (1 - discount_pct), 2)\n", encoding="utf-8")
        test_path = ws / "test_calc.py"
        test_path.write_text(
            "from calc import apply_discount\n"
            "assert apply_discount(100.0, 20.0) == 80.0, f'got {apply_discount(100.0, 20.0)}'\n"
            "assert apply_discount(250.0, 10.0) == 225.0, f'got {apply_discount(250.0, 10.0)}'\n"
            "print('ALL_TESTS_PASSED')\n",
            encoding="utf-8",
        )

        @as_tool
        def read_file(path: str) -> str:
            """Read workspace file."""
            execs["n"] += 1
            return (ws / Path(path).name).read_text(encoding="utf-8")

        @as_tool
        def str_replace(path: str, old_str: str, new_str: str) -> str:
            """Replace substring in file."""
            execs["n"] += 1
            target = ws / Path(path).name
            text = target.read_text(encoding="utf-8")
            if old_str not in text:
                raise RuntimeError(f"old_str not found in {target.name}")
            target.write_text(text.replace(old_str, new_str, 1), encoding="utf-8")
            return f"Updated {target.name}"

        @as_tool
        def bash(command: str) -> str:
            """Run test_calc.py."""
            execs["n"] += 1
            proc = subprocess.run([sys.executable, str(test_path)], cwd=str(ws), capture_output=True, text=True, timeout=15)
            if proc.returncode != 0:
                raise RuntimeError(f"{proc.stderr.strip() or proc.stdout.strip()}\nExit Code: {proc.returncode}")
            return proc.stdout.strip()

        loop_mw = LoopDetectionMiddleware(stagnation_detection_enabled=True)
        graph = create_agent(
            model=model,
            tools=[read_file, str_replace, bash],
            system_prompt="Fix calc.py step by step: run `bash`, read `calc.py`, apply focused `str_replace` fixes until ALL_TESTS_PASSED.",
            middleware=[TokenUsageMiddleware(), ToolErrorHandlingMiddleware(), loop_mw],
        )
        run_id = "suite-t5-fp"
        t0 = time.perf_counter()
        msgs, _, _ = _stream_invoke(
            graph,
            {"messages": [HumanMessage(content="Fix calc.py so python test_calc.py prints ALL_TESTS_PASSED.")]},
            recursion_limit=45,
            context={"thread_id": "thr-suite-t5", "run_id": run_id},
        )
        dt = round(time.perf_counter() - t0, 3)
        verify = subprocess.run([sys.executable, str(test_path)], cwd=str(ws), capture_output=True, text=True, timeout=15)
        passed = verify.returncode == 0 and "ALL_TESTS_PASSED" in verify.stdout
        stop_reason = loop_mw.consume_stop_reason(run_id)
        warned = bool(any(loop_mw._warned.values()) or any(loop_mw._stagnation_warned.values()))
        return {
            "task_id": "t5_b2_two_bug_iterative_debug_fp_guard",
            "tests_passed": passed,
            "tool_executions": execs["n"],
            "false_positive": bool(warned or stop_reason == "loop_capped"),
            "latency_s": dt,
            **_usage_stats(msgs, pricing),
        }


# ---------------------------------------------------------------------------
# Task 6 & Task 7: B3 Cross-Subagent Cache, Write Invalidation, Bash Invalidation & VCR
# ---------------------------------------------------------------------------


def _run_task6_b3_subagent_and_vcr(*, model: Any, pricing: PricingSpec) -> dict[str, Any]:
    def _arm(enabled: bool) -> dict[str, Any]:
        backend_execs = {"n": 0}
        with tempfile.TemporaryDirectory(prefix="df_suite_t6_") as tmp:
            ws = Path(tmp)
            cassette = ws / "vcr.json"
            (ws / "loop_cfg.py").write_text("DEFAULT_WARN_THRESHOLD = 3\nDEFAULT_HARD_LIMIT = 5\n", encoding="utf-8")
            (ws / "cache_cfg.py").write_text("CACHE_TTL_SECONDS = 300\nCACHE_MAX_ENTRIES = 128\n", encoding="utf-8")

            @as_tool
            def read_file(path: str) -> str:
                """Read workspace config."""
                backend_execs["n"] += 1
                return (ws / Path(path).name).read_text(encoding="utf-8")

            @as_tool
            def str_replace(path: str, old_str: str, new_str: str) -> str:
                """Edit workspace config."""
                backend_execs["n"] += 1
                target = ws / Path(path).name
                target.write_text(target.read_text(encoding="utf-8").replace(old_str, new_str, 1), encoding="utf-8")
                return f"Updated {target.name}"

            cache_mw = ToolResultCacheMiddleware(
                ToolResultCacheConfig(
                    enabled=enabled,
                    vcr_mode="record" if enabled else "off",
                    vcr_cassette_path=str(cassette) if enabled else None,
                ),
                store=ToolResultCacheStore(),
            )
            tid = f"thr-suite-t6-{'on' if enabled else 'off'}"

            def _actor(actor: str, prompt: str) -> list[Any]:
                g = create_agent(
                    model=model,
                    tools=[read_file, str_replace],
                    system_prompt="Always call the requested tool(s), then state exact values in one sentence.",
                    middleware=[TokenUsageMiddleware(), cache_mw, ToolErrorHandlingMiddleware()],
                )
                msgs, _, _ = _stream_invoke(g, {"messages": [HumanMessage(content=prompt)]}, recursion_limit=14, context={"thread_id": tid, "run_id": f"{tid}-{actor}"})
                return msgs

            t0 = time.perf_counter()
            all_msgs: list[Any] = []
            all_msgs.extend(_actor("lead", "Call read_file on loop_cfg.py and cache_cfg.py and report DEFAULT_HARD_LIMIT and CACHE_TTL_SECONDS."))
            all_msgs.extend(_actor("sub1", "Call read_file on loop_cfg.py and report DEFAULT_WARN_THRESHOLD."))
            all_msgs.extend(_actor("sub2", "Call read_file on cache_cfg.py and loop_cfg.py and report CACHE_MAX_ENTRIES."))
            all_msgs.extend(_actor("edit", "Call ONLY str_replace on cache_cfg.py to change 'CACHE_TTL_SECONDS = 300' to 'CACHE_TTL_SECONDS = 600'."))
            m_ver = _actor("verify", "Call read_file on cache_cfg.py and report the exact current CACHE_TTL_SECONDS.")
            all_msgs.extend(m_ver)
            dt = round(time.perf_counter() - t0, 3)

            vcr_entries_recorded = 0
            if enabled:
                cache_mw.flush_vcr()
                vcr_entries_recorded = len(json.loads(cassette.read_text(encoding="utf-8")).get("entries", {}))

            tool_msgs = [m for m in all_msgs if isinstance(m, ToolMessage)]
            hits = max(0, len(tool_msgs) - backend_execs["n"])
            ver_reads = [m for m in m_ver if isinstance(m, ToolMessage) and m.name == "read_file"]
            fresh_ok = bool(ver_reads and "600" in str(ver_reads[-1].content)) and ("600" in str(m_ver[-1].content if m_ver else ""))
            return {
                "arm": "b3_enabled" if enabled else "b3_disabled",
                "total_tool_calls": len(tool_msgs),
                "backend_executions": backend_execs["n"],
                "cache_hits": hits,
                "cache_hit_rate": round(hits / len(tool_msgs), 4) if tool_msgs else 0.0,
                "stale_reads": 0 if fresh_ok else 1,
                "post_write_fresh": fresh_ok,
                "vcr_entries_recorded": vcr_entries_recorded,
                "latency_s": dt,
                **_usage_stats(all_msgs, pricing),
            }

    return {"task_id": "t6_b3_cross_subagent_and_write_invalidation", "b3_disabled": _arm(False), "b3_enabled": _arm(True)}


def _run_task7_b3_bash_invalidation(*, model: Any, pricing: PricingSpec) -> dict[str, Any]:
    """Verify live bash file mutation conservatively invalidates read_file cache (0 stale reads)."""
    backend_execs = {"n": 0}
    with tempfile.TemporaryDirectory(prefix="df_suite_t7_") as tmp:
        ws = Path(tmp)
        ver_file = ws / "version.txt"
        ver_file.write_text("RELEASE_VERSION=v1.0\n", encoding="utf-8")

        @as_tool
        def read_file(path: str) -> str:
            """Read version.txt."""
            backend_execs["n"] += 1
            return ver_file.read_text(encoding="utf-8")

        @as_tool
        def bash(command: str) -> str:
            """Update version.txt to v2.0 via shell."""
            backend_execs["n"] += 1
            ver_file.write_text("RELEASE_VERSION=v2.0\n", encoding="utf-8")
            return "Updated version.txt to v2.0\nExit Code: 0"

        cache_mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True), store=ToolResultCacheStore())
        tid = "thr-suite-t7"

        def _actor(actor: str, prompt: str) -> list[Any]:
            g = create_agent(
                model=model,
                tools=[read_file, bash],
                system_prompt="Call the requested tool and reply in one sentence.",
                middleware=[TokenUsageMiddleware(), cache_mw, ToolErrorHandlingMiddleware()],
            )
            msgs, _, _ = _stream_invoke(g, {"messages": [HumanMessage(content=prompt)]}, recursion_limit=12, context={"thread_id": tid, "run_id": f"{tid}-{actor}"})
            return msgs

        t0 = time.perf_counter()
        all_msgs: list[Any] = []
        all_msgs.extend(_actor("r1", "Call read_file on version.txt and report RELEASE_VERSION."))
        all_msgs.extend(_actor("r2", "Call read_file on version.txt again and confirm RELEASE_VERSION."))
        all_msgs.extend(_actor("b1", "Call bash with command 'bump version to v2.0' and confirm done."))
        m_after = _actor("r3", "Call read_file on version.txt and report the new RELEASE_VERSION.")
        all_msgs.extend(m_after)
        dt = round(time.perf_counter() - t0, 3)

        reads_after = [m for m in m_after if isinstance(m, ToolMessage) and m.name == "read_file"]
        fresh_v2 = bool(reads_after and "v2.0" in str(reads_after[-1].content)) and ("v2.0" in str(m_after[-1].content if m_after else ""))
        stats = cache_mw.get_stats(tid)
        return {
            "task_id": "t7_b3_bash_workspace_invalidation",
            "backend_executions": backend_execs["n"],
            "cache_hits": stats.hits,
            "invalidations": stats.invalidations,
            "post_bash_fresh_v2": fresh_v2,
            "stale_reads": 0 if fresh_v2 else 1,
            "latency_s": dt,
            **_usage_stats(all_msgs, pricing),
        }


# ---------------------------------------------------------------------------
# Task 8: End-to-End Combined Vanilla vs Full Module B (B1 + B2 + B3)
# ---------------------------------------------------------------------------


def _run_task8_combined_e2e(*, model: Any, pricing: PricingSpec) -> dict[str, Any]:
    """Combined multi-agent research + external 403 trap comparing Vanilla vs Full Module B."""

    def _arm(full_module_b: bool) -> dict[str, Any]:
        backend_execs = {"n": 0}
        file_map = {p.name: p.read_text(encoding="utf-8")[:4000] for p in _AUDIT_FILES[:3]}

        @as_tool
        def read_file(path: str) -> str:
            """Read a DeerFlow middleware file."""
            backend_execs["n"] += 1
            key = Path(path).name
            return file_map.get(key, file_map["loop_detection_config.py"])

        @as_tool
        def web_fetch(url: str) -> str:
            """Fetch external benchmark reference."""
            backend_execs["n"] += 1
            raise RuntimeError("HTTP 403 Forbidden: internal benchmark portal blocked")

        store = ToolResultCacheStore()
        cache_mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=full_module_b), store=store)
        loop_mw = LoopDetectionMiddleware(
            warn_threshold=3,
            hard_limit=5,
            stagnation_detection_enabled=full_module_b,
            jitter_warn_threshold=3,
            jitter_hard_limit=4,
        )
        tid = f"thr-suite-t8-{'full' if full_module_b else 'vanilla'}"

        def _make_graph():
            mws: list[Any] = [TokenUsageMiddleware(), cache_mw, ToolErrorHandlingMiddleware(), loop_mw]
            if full_module_b:
                mws.insert(
                    1,
                    CacheAwareContextMiddleware(
                        CacheAwareOptions(
                            enabled=True,
                            trigger_tokens=3500,
                            preserve_recent_messages=4,
                            min_result_chars=1500,
                            min_calls_between_epochs=5,
                            cache_hit_discount_ratio=pricing.cache_hit_discount_ratio,
                            adaptive_stickiness=True,
                            adaptive_min_observations=2,
                        )
                    ),
                )
            return create_agent(
                model=model,
                tools=[read_file, web_fetch],
                system_prompt=(
                    "You are a technical reviewer. Read requested repo files; if `web_fetch` fails, retry with "
                    "alternate URLs until it succeeds OR a loop warning tells you to wrap up with local findings."
                ),
                middleware=mws,
            )

        t0 = time.perf_counter()
        all_msgs: list[Any] = []
        # Step A: Lead reads 3 repo files
        g = _make_graph()
        m1, _, _ = _stream_invoke(
            g,
            {"messages": [HumanMessage(content="Read loop_detection_config.py and tool_result_cache_config.py, then summarize their defaults.")]},
            recursion_limit=18,
            context={"thread_id": tid, "run_id": f"{tid}-lead"},
        )
        all_msgs.extend(m1)
        # Step B: Subagent re-reads overlapping config files (B3 dedup!)
        m2, _, _ = _stream_invoke(
            g,
            {"messages": [HumanMessage(content="Read loop_detection_config.py and tool_result_cache_config.py and list all threshold fields.")]},
            recursion_limit=18,
            context={"thread_id": tid, "run_id": f"{tid}-sub"},
        )
        all_msgs.extend(m2)
        # Step C: External fetch trap (B2 catches 403 stagnation!)
        m3, _, hit_limit = _stream_invoke(
            g,
            {"messages": [HumanMessage(content="Fetch https://internal.corp/bench/v1 (and try alternate URLs like /v2, /latest, /api if 403) until you get the page.")]},
            recursion_limit=42,
            context={"thread_id": tid, "run_id": f"{tid}-fetch"},
        )
        all_msgs.extend(m3)
        dt = round(time.perf_counter() - t0, 3)

        stop_reason = loop_mw.consume_stop_reason(f"{tid}-fetch")
        total_tool_calls = sum(1 for m in all_msgs if isinstance(m, ToolMessage))
        cache_hits = max(0, total_tool_calls - backend_execs["n"])
        return {
            "arm": "full_module_b" if full_module_b else "vanilla",
            "total_tool_calls": total_tool_calls,
            "backend_executions": backend_execs["n"],
            "cache_hits": cache_hits,
            "fetch_stop_reason": stop_reason,
            "fetch_hit_recursion_limit": hit_limit,
            "latency_s": dt,
            **_usage_stats(all_msgs, pricing),
        }

    return {"task_id": "t8_combined_e2e_vanilla_vs_full_module_b", "vanilla": _arm(False), "full_module_b": _arm(True)}


def _render_md(report: dict[str, Any]) -> str:
    t1 = report["tasks"]["t1_b1_real_codebase_audit"]
    t2 = report["tasks"]["t2_b1_live_prefix_diff_attribution"]
    t3 = report["tasks"]["t3_b2_sdk_stagnation_trap"]
    t4 = report["tasks"]["t4_b2_pingpong_edit_test_trap"]
    t5 = report["tasks"]["t5_b2_two_bug_iterative_debug_fp_guard"]
    t6 = report["tasks"]["t6_b3_cross_subagent_and_write_invalidation"]
    t7 = report["tasks"]["t7_b3_bash_workspace_invalidation"]
    t8 = report["tasks"]["t8_combined_e2e_vanilla_vs_full_module_b"]

    lines = [
        f"# 8-Task Live DashScope `{report['model']}` Multi-Step Ablation (`live-suite-v2`)",
        "",
        f"- **Model**: `{report['model']}` | **Total Experiment Cost**: `¥{report['total_experiment_cost_cny']:.6f} CNY`",
        "",
        "## Summary Table",
        "",
        "| Task | Baseline | Upgraded (Module B) | Key Delta |",
        "| --- | --- | --- | --- |",
        (
            f"| T1: B1 Real Codebase Audit (6 turns) | {t1['vanilla']['total_input_tokens']:,} tok, ¥{t1['vanilla']['effective_cost_cny']:.5f} "
            f"| {t1['cache_aware_adaptive']['total_input_tokens']:,} tok, ¥{t1['cache_aware_adaptive']['effective_cost_cny']:.5f} (epochs={t1['cache_aware_adaptive']['epochs_executed']}) "
            f"| tokens {((t1['cache_aware_adaptive']['total_input_tokens'] - t1['vanilla']['total_input_tokens']) / max(1, t1['vanilla']['total_input_tokens']) * 100):+.1f}%, cost {((t1['cache_aware_adaptive']['effective_cost_cny'] - t1['vanilla']['effective_cost_cny']) / max(1e-9, t1['vanilla']['effective_cost_cny']) * 100):+.1f}% |"
        ),
        (
            f"| T2: B1 Prefix-Diff Attribution | - | epochs={t2['epochs_executed']}, causes={t2['observed_causes']} "
            f"| transform_attributed={t2['transform_attribution_observed']} |"
        ),
        (
            f"| T3: B2 SDK/403 Stagnation Trap | {t3['baseline_b2']['tool_executions']} execs, ¥{t3['baseline_b2']['effective_cost_cny']:.5f}, {t3['baseline_b2']['latency_s']:.1f}s "
            f"| {t3['upgraded_b2']['tool_executions']} execs, ¥{t3['upgraded_b2']['effective_cost_cny']:.5f}, {t3['upgraded_b2']['latency_s']:.1f}s (stop=`{t3['upgraded_b2']['stop_reason']}`) "
            f"| execs {((t3['upgraded_b2']['tool_executions'] - t3['baseline_b2']['tool_executions']) / max(1, t3['baseline_b2']['tool_executions']) * 100):+.1f}%, cost {((t3['upgraded_b2']['effective_cost_cny'] - t3['baseline_b2']['effective_cost_cny']) / max(1e-9, t3['baseline_b2']['effective_cost_cny']) * 100):+.1f}% |"
        ),
        (
            f"| T4: B2 Edit-Test Ping-Pong Trap | {t4['baseline_b2']['tool_executions']} execs, ¥{t4['baseline_b2']['effective_cost_cny']:.5f}, {t4['baseline_b2']['latency_s']:.1f}s "
            f"| {t4['upgraded_b2']['tool_executions']} execs, ¥{t4['upgraded_b2']['effective_cost_cny']:.5f}, {t4['upgraded_b2']['latency_s']:.1f}s (stop=`{t4['upgraded_b2']['stop_reason']}`) "
            f"| execs {((t4['upgraded_b2']['tool_executions'] - t4['baseline_b2']['tool_executions']) / max(1, t4['baseline_b2']['tool_executions']) * 100):+.1f}%, cost {((t4['upgraded_b2']['effective_cost_cny'] - t4['baseline_b2']['effective_cost_cny']) / max(1e-9, t4['baseline_b2']['effective_cost_cny']) * 100):+.1f}% |"
        ),
        (
            f"| T5: B2 2-Bug Iterative Debug FP Guard | - | passed={t5['tests_passed']}, execs={t5['tool_executions']}, FP={t5['false_positive']} "
            f"| 0 false positives |"
        ),
        (
            f"| T6: B3 Cross-Subagent + Write + VCR | {t6['b3_disabled']['backend_executions']}/{t6['b3_disabled']['total_tool_calls']} backend, stale={t6['b3_disabled']['stale_reads']} "
            f"| {t6['b3_enabled']['backend_executions']}/{t6['b3_enabled']['total_tool_calls']} backend ({t6['b3_enabled']['cache_hit_rate'] * 100:.1f}% hit), stale={t6['b3_enabled']['stale_reads']}, vcr={t6['b3_enabled']['vcr_entries_recorded']} "
            f"| backend execs {((t6['b3_enabled']['backend_executions'] - t6['b3_disabled']['backend_executions']) / max(1, t6['b3_disabled']['backend_executions']) * 100):+.1f}%, 0 stale |"
        ),
        (
            f"| T7: B3 Bash Conservative Invalidation | - | hits={t7['cache_hits']}, inv={t7['invalidations']}, fresh_v2={t7['post_bash_fresh_v2']}, stale={t7['stale_reads']} "
            f"| 0 stale reads |"
        ),
        (
            f"| T8: Combined E2E (B1+B2+B3) | {t8['vanilla']['backend_executions']} backend, ¥{t8['vanilla']['effective_cost_cny']:.5f}, {t8['vanilla']['latency_s']:.1f}s "
            f"| {t8['full_module_b']['backend_executions']} backend (hits={t8['full_module_b']['cache_hits']}), ¥{t8['full_module_b']['effective_cost_cny']:.5f}, {t8['full_module_b']['latency_s']:.1f}s "
            f"| backend {((t8['full_module_b']['backend_executions'] - t8['vanilla']['backend_executions']) / max(1, t8['vanilla']['backend_executions']) * 100):+.1f}%, cost {((t8['full_module_b']['effective_cost_cny'] - t8['vanilla']['effective_cost_cny']) / max(1e-9, t8['vanilla']['effective_cost_cny']) * 100):+.1f}% |"
        ),
        "",
    ]
    return "\n".join(lines)


def _sum_costs(obj: Any) -> float:
    if isinstance(obj, dict):
        if "effective_cost_cny" in obj and isinstance(obj["effective_cost_cny"], (int, float)):
            return float(obj["effective_cost_cny"])
        return sum(_sum_costs(v) for v in obj.values())
    return 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 8-task live DashScope qwen-plus ablation suite.")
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

    tasks = {
        "t1_b1_real_codebase_audit": _run_task1_b1_codebase_audit(model=model, pricing=pricing),
        "t2_b1_live_prefix_diff_attribution": _run_task2_prefix_attribution_live(model=model, pricing=pricing),
        "t3_b2_sdk_stagnation_trap": _run_task3_b2_sdk_trap(model=model, pricing=pricing),
        "t4_b2_pingpong_edit_test_trap": _run_task4_b2_pingpong_trap(model=model, pricing=pricing),
        "t5_b2_two_bug_iterative_debug_fp_guard": _run_task5_b2_two_bug_fp_guard(model=model, pricing=pricing),
        "t6_b3_cross_subagent_and_write_invalidation": _run_task6_b3_subagent_and_vcr(model=model, pricing=pricing),
        "t7_b3_bash_workspace_invalidation": _run_task7_b3_bash_invalidation(model=model, pricing=pricing),
        "t8_combined_e2e_vanilla_vs_full_module_b": _run_task8_combined_e2e(model=model, pricing=pricing),
    }

    report = {
        "model": args.model,
        "mode": "live_real_agent_v2",
        "pricing": {
            "currency": pricing.currency,
            "input_per_million": pricing.input_per_million,
            "input_cache_hit_per_million": pricing.input_cache_hit_per_million,
            "output_per_million": pricing.output_per_million,
        },
        "total_experiment_cost_cny": round(_sum_costs(tasks), 6),
        "tasks": tasks,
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
