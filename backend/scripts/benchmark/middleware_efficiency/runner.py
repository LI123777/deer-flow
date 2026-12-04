"""Deterministic offline benchmark runner for DeerFlow Module B middlewares.

Exercises production DeerFlow middlewares (`LoopDetectionMiddleware`,
`ToolErrorHandlingMiddleware`, `ToolOutputBudgetMiddleware`) inside real
LangChain `create_agent` graphs with scripted models and tools (zero network,
zero credentials, deterministic ordering and provenance).
"""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, override

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelCallResult, ModelRequest, ModelResponse
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import tool as as_tool
from pydantic import PrivateAttr

from deerflow.agents.middlewares.loop_detection_middleware import LoopDetectionMiddleware
from deerflow.agents.middlewares.tool_error_handling_middleware import ToolErrorHandlingMiddleware
from deerflow.agents.middlewares.tool_output_budget_middleware import ToolOutputBudgetMiddleware
from deerflow.config.tool_output_config import ToolOutputConfig

from .metrics import DeepSeekPrefixCacheSimulator, PricingSpec
from .scenarios import (
    DATASET_VERSION,
    ContextTrajectoryScenario,
    build_b1_scenarios,
    build_b2_scenarios,
    build_b3_scenarios,
    dataset_sha256,
)

FIXED_CLOCK_ISO = "2026-12-02T00:00:00Z"


class _CapturingScriptedModel(FakeMessagesListChatModel):
    """Fake chat model that captures every outgoing model request's messages."""

    _seen_messages: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    @property
    def seen_messages(self) -> list[list[BaseMessage]]:
        return self._seen_messages

    def bind_tools(
        self,
        tools: Any,
        *,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> Runnable:
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._seen_messages.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


class _NaivePerTurnPruneMiddleware(AgentMiddleware[AgentState]):
    """Reference anti-pattern: shortens old read-only tool outputs every turn.

    Replicates the cache-busting failure mode documented in
    `examples/deerflow-extension-jev-context/README.md`: mutating historical
    ToolMessages on every turn shrinks raw input tokens, but invalidates the
    provider's KV prefix cache from the earliest modified message onward.
    """

    def __init__(self, *, keep_recent_messages: int = 6, min_chars: int = 1200, edge_chars: int = 240) -> None:
        super().__init__()
        self._keep_recent = keep_recent_messages
        self._min_chars = min_chars
        self._edge_chars = edge_chars

    def _prune_messages(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        cutoff = max(0, len(messages) - self._keep_recent)
        out: list[BaseMessage] = []
        for idx, msg in enumerate(messages):
            if idx < cutoff and isinstance(msg, ToolMessage) and msg.name in {"read_file", "grep", "glob", "ls", "web_fetch", "web_search"} and isinstance(msg.content, str) and len(msg.content) >= self._min_chars:
                omitted = max(0, len(msg.content) - self._edge_chars * 2)
                shortened = f"{msg.content[: self._edge_chars]}\n[naive-pruned: {msg.name} output shortened from {len(msg.content)} chars ({omitted} omitted)]\n{msg.content[-self._edge_chars :]}"
                out.append(msg.model_copy(update={"content": shortened}))
            else:
                out.append(msg)
        return out

    @override
    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelCallResult:
        return handler(request.override(messages=self._prune_messages(list(request.messages))))


def _git_revision() -> str:
    repo_root = Path(__file__).resolve().parents[4]
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "unknown"


def _build_b2_tools(outcomes: list[dict[str, Any]], exec_counter: dict[str, int]) -> list[Any]:
    cursor = {"idx": 0}

    def _next_outcome(tool_name: str) -> str:
        idx = cursor["idx"]
        cursor["idx"] += 1
        exec_counter["count"] += 1
        outcome = outcomes[idx] if idx < len(outcomes) else {"content": "ok", "status": "success"}
        if outcome.get("status") == "error":
            raise RuntimeError(str(outcome.get("content", f"{tool_name} error")))
        return str(outcome.get("content", "ok"))

    @as_tool
    def bash(command: str) -> str:
        """Run a scripted bash command."""
        return _next_outcome("bash")

    @as_tool
    def web_search(query: str) -> str:
        """Run a scripted web search."""
        return _next_outcome("web_search")

    @as_tool
    def web_fetch(url: str) -> str:
        """Run a scripted web fetch."""
        return _next_outcome("web_fetch")

    @as_tool
    def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Run a scripted file read."""
        return _next_outcome("read_file")

    @as_tool
    def write_file(path: str, content: str) -> str:
        """Run a scripted file write."""
        return _next_outcome("write_file")

    @as_tool
    def str_replace(path: str, old_str: str, new_str: str) -> str:
        """Run a scripted string replacement."""
        return _next_outcome("str_replace")

    return [bash, web_search, web_fetch, read_file, write_file, str_replace]


def run_b2_suite(
    *,
    loop_middleware_factory: Callable[[], LoopDetectionMiddleware] | None = None,
) -> dict[str, Any]:
    """Run all 10 synthetic B2 scenarios against real LoopDetectionMiddleware."""
    scenarios = build_b2_scenarios()
    factory = loop_middleware_factory or (
        lambda: LoopDetectionMiddleware(
            warn_threshold=3,
            hard_limit=5,
            window_size=20,
            tool_freq_warn=100,
            tool_freq_hard_limit=200,
        )
    )

    rows: list[dict[str, Any]] = []
    for case in scenarios:
        exec_counter = {"count": 0}
        tools = _build_b2_tools(case.scripted_outcomes, exec_counter)
        responses = [
            AIMessage(
                content="",
                tool_calls=[{"id": f"call_{i}", "name": spec["name"], "args": spec["args"]}],
            )
            for i, spec in enumerate(case.scripted_calls, start=1)
        ]
        # Terminal response if graph wasn't hard-stopped earlier
        responses.append(AIMessage(content="Finished task."))
        # Extra safety response in case a warning causes another turn
        responses.append(AIMessage(content="Wrapped up after warning."))

        model = _CapturingScriptedModel(responses=responses)
        loop_mw = factory()
        err_mw = ToolErrorHandlingMiddleware()
        graph = create_agent(model=model, tools=tools, middleware=[err_mw, loop_mw])

        run_id = f"bench-{case.case_id}"
        graph.invoke(
            {"messages": [HumanMessage(content=f"Execute scenario {case.case_id}.")]},
            context={"thread_id": f"thr-{case.case_id}", "run_id": run_id},
        )

        stop_reason = loop_mw.consume_stop_reason(run_id)
        hard_stopped = stop_reason == "loop_capped"
        warn_turn: int | None = None
        for turn_idx, seen in enumerate(model.seen_messages, start=1):
            if any(isinstance(m, HumanMessage) and isinstance(m.content, str) and ("[LOOP DETECTED]" in m.content or "[STAGNATION DETECTED]" in m.content) for m in seen):
                warn_turn = turn_idx
                break

        intervened = hard_stopped or (warn_turn is not None)
        passed = intervened == case.expect_intervention
        rows.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "synthetic": case.synthetic,
                "expect_intervention": case.expect_intervention,
                "warned": warn_turn is not None,
                "warn_turn": warn_turn,
                "hard_stopped": hard_stopped,
                "stop_reason": stop_reason,
                "model_calls": len(model.seen_messages),
                "tool_executions": exec_counter["count"],
                "scripted_calls_total": len(case.scripted_calls),
                "passed": passed,
            }
        )

    tp_cases = [r for r in rows if r["expect_intervention"]]
    fp_cases = [r for r in rows if not r["expect_intervention"]]
    tp_caught = sum(1 for r in tp_cases if r["hard_stopped"] or r["warned"])
    tp_hard_stopped = sum(1 for r in tp_cases if r["hard_stopped"])
    fp_triggered = sum(1 for r in fp_cases if r["hard_stopped"] or r["warned"])

    return {
        "suite": "b2_loop_stagnation",
        "cases_total": len(rows),
        "stagnation_cases_total": len(tp_cases),
        "stagnation_caught": tp_caught,
        "stagnation_hard_stopped": tp_hard_stopped,
        "stagnation_recall": round(tp_caught / len(tp_cases), 4) if tp_cases else 0.0,
        "legitimate_cases_total": len(fp_cases),
        "false_positives": fp_triggered,
        "false_positive_rate": round(fp_triggered / len(fp_cases), 4) if fp_cases else 0.0,
        "overall_pass_rate": round(sum(1 for r in rows if r["passed"]) / len(rows), 4) if rows else 0.0,
        "cases": rows,
    }


def run_b3_suite(
    *,
    tool_cache_middleware_factory: Callable[[], AgentMiddleware[AgentState]] | None = None,
) -> dict[str, Any]:
    """Run all 6 synthetic B3 scenarios measuring dedup hit rate and stale-read safety."""
    scenarios = build_b3_scenarios()
    rows: list[dict[str, Any]] = []

    for case in scenarios:
        backend_execs = {"count": 0}
        stale_reads = 0
        op_cursor = {"idx": 0}
        ops = case.operations

        def _make_tool_fn(expected_name: str):
            def _exec(**kwargs: Any) -> str:
                idx = op_cursor["idx"]
                backend_execs["count"] += 1
                op = ops[idx]
                if op.get("status") == "error":
                    raise RuntimeError(str(op["mock_output"]))
                return str(op["mock_output"])

            return _exec

        @as_tool
        def web_search(query: str) -> str:
            """Scripted web search."""
            return _make_tool_fn("web_search")(query=query)

        @as_tool
        def web_fetch(url: str) -> str:
            """Scripted web fetch."""
            return _make_tool_fn("web_fetch")(url=url)

        @as_tool
        def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
            """Scripted file read."""
            return _make_tool_fn("read_file")(path=path, start_line=start_line, end_line=end_line)

        @as_tool
        def grep(path: str, pattern: str) -> str:
            """Scripted grep."""
            return _make_tool_fn("grep")(path=path, pattern=pattern)

        @as_tool
        def write_file(path: str, content: str) -> str:
            """Scripted file write."""
            return _make_tool_fn("write_file")(path=path, content=content)

        @as_tool
        def bash(command: str) -> str:
            """Scripted bash."""
            return _make_tool_fn("bash")(command=command)

        tools = [web_search, web_fetch, read_file, grep, write_file, bash]
        err_mw = ToolErrorHandlingMiddleware()
        cache_mw = tool_cache_middleware_factory() if tool_cache_middleware_factory is not None else None
        middlewares: list[AgentMiddleware] = [err_mw] if cache_mw is None else [cache_mw, err_mw]

        # Run each operation in sequence across actors sharing one thread_id (simulating lead + subagents)
        observed_outputs: list[str] = []
        for op_idx, op in enumerate(ops):
            op_cursor["idx"] = op_idx
            responses = [
                AIMessage(content="", tool_calls=[{"id": f"op_{op_idx}", "name": op["tool"], "args": op["args"]}]),
                AIMessage(content="done"),
            ]
            model = _CapturingScriptedModel(responses=responses)
            graph = create_agent(model=model, tools=tools, middleware=middlewares)
            result = graph.invoke(
                {"messages": [HumanMessage(content=f"{op['actor']} step {op_idx}")]},
                context={"thread_id": f"thr-{case.case_id}", "run_id": f"run-{case.case_id}-{op['actor']}"},
            )
            tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
            actual = str(tool_msgs[-1].content) if tool_msgs else ""
            observed_outputs.append(actual)
            if op["expect_content"] not in actual:
                stale_reads += 1

        total_calls = len(ops)
        hits = max(0, total_calls - backend_execs["count"])
        rows.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "synthetic": case.synthetic,
                "total_calls": total_calls,
                "backend_executions": backend_execs["count"],
                "cache_hits": hits,
                "cache_hit_rate": round(hits / total_calls, 4) if total_calls else 0.0,
                "expected_min_hits_with_b3": case.expected_min_cache_hits_with_b3,
                "stale_reads": stale_reads,
                "stale_safe": stale_reads == 0,
            }
        )

    total_calls_all = sum(r["total_calls"] for r in rows)
    total_hits_all = sum(r["cache_hits"] for r in rows)
    total_stale = sum(r["stale_reads"] for r in rows)
    return {
        "suite": "b3_tool_result_cache",
        "cases_total": len(rows),
        "total_tool_calls": total_calls_all,
        "total_backend_executions": sum(r["backend_executions"] for r in rows),
        "total_cache_hits": total_hits_all,
        "overall_cache_hit_rate": round(total_hits_all / total_calls_all, 4) if total_calls_all else 0.0,
        "total_stale_reads": total_stale,
        "stale_safety_rate": round(sum(1 for r in rows if r["stale_safe"]) / len(rows), 4) if rows else 1.0,
        "cases": rows,
    }


def _make_payload(tag: str, chars: int) -> str:
    line = f"[{tag}] structured payload line with metrics latency_ms=42 cache_block=64 status=ok\n"
    repeats = max(1, (chars // len(line)) + 1)
    return (line * repeats)[:chars]


def _run_b1_arm(
    case: ContextTrajectoryScenario,
    arm_name: str,
    middlewares: list[AgentMiddleware],
    pricing: PricingSpec,
) -> dict[str, Any]:
    """Execute one B1 context trajectory under a given middleware arm."""
    turn_payloads: dict[str, str] = {}

    @as_tool
    def read_file(path: str) -> str:
        """Read synthetic file payload."""
        return turn_payloads.get(f"read:{path}", _make_payload(path, 4000))

    @as_tool
    def grep(path: str, pattern: str) -> str:
        """Search synthetic file payload."""
        return turn_payloads.get(f"grep:{path}", _make_payload(path, 4000))

    @as_tool
    def write_file(path: str, content: str) -> str:
        """Write synthetic file payload."""
        return f"Successfully wrote {len(content)} chars to {path}"

    responses: list[AIMessage] = []
    for spec in case.turn_specs:
        t = spec["turn"]
        tool_name = spec["tool"]
        path = spec["path"]
        if tool_name == "write_file":
            content = _make_payload(f"{case.case_id}-w{t}", int(spec["content_chars"]))
            responses.append(
                AIMessage(
                    content=f"Writing update {t}.",
                    tool_calls=[{"id": f"b1_{t}", "name": "write_file", "args": {"path": path, "content": content}}],
                )
            )
        elif tool_name == "read_file":
            turn_payloads[f"read:{path}"] = _make_payload(f"{case.case_id}-r{t}", int(spec["result_chars"]))
            responses.append(
                AIMessage(
                    content=f"Reading {path}.",
                    tool_calls=[{"id": f"b1_{t}", "name": "read_file", "args": {"path": path}}],
                )
            )
        else:
            turn_payloads[f"grep:{path}"] = _make_payload(f"{case.case_id}-g{t}", int(spec["result_chars"]))
            responses.append(
                AIMessage(
                    content=f"Searching {path}.",
                    tool_calls=[{"id": f"b1_{t}", "name": "grep", "args": {"path": path, "pattern": "Middleware"}}],
                )
            )
    responses.append(AIMessage(content="Final consolidated architecture report complete."))

    sys_prompt = _make_payload("system-prompt", case.system_prompt_chars)
    model = _CapturingScriptedModel(responses=responses)
    graph = create_agent(
        model=model,
        tools=[read_file, grep, write_file],
        system_prompt=sys_prompt,
        middleware=middlewares,
    )
    graph.invoke(
        {"messages": [HumanMessage(content=f"Run long-horizon analysis {case.case_id}.")]},
        context={"thread_id": f"thr-{case.case_id}-{arm_name}", "run_id": f"run-{case.case_id}-{arm_name}"},
    )

    sim = DeepSeekPrefixCacheSimulator(pricing=pricing)
    summary = sim.evaluate_trace(model.seen_messages)
    return {
        "case_id": case.case_id,
        "arm": arm_name,
        "turns": summary.turns,
        "total_input_tokens": summary.total_input_tokens,
        "total_cache_read_tokens": summary.total_cache_read_tokens,
        "total_cache_miss_tokens": summary.total_cache_miss_tokens,
        "overall_cache_hit_rate": summary.overall_cache_hit_rate,
        "total_effective_cost_cny": summary.total_effective_cost,
        "cache_bust_count": summary.cache_bust_count,
        "cache_bust_turns": summary.cache_bust_turns,
    }


def run_b1_suite(
    *,
    extra_arms: dict[str, Callable[[], list[AgentMiddleware]]] | None = None,
    pricing: PricingSpec | None = None,
) -> dict[str, Any]:
    """Run all 4 synthetic B1 trajectories across baseline, elide-writes, naive-prune, and extra arms."""
    spec = pricing or PricingSpec()
    scenarios = build_b1_scenarios()

    arm_builders: dict[str, Callable[[], list[AgentMiddleware]]] = {
        "vanilla_baseline": lambda: [
            ToolOutputBudgetMiddleware(ToolOutputConfig(enabled=True, externalize_min_chars=12000, elide_superseded_writes=False)),
            ToolErrorHandlingMiddleware(),
        ],
        "elide_superseded_writes": lambda: [
            ToolOutputBudgetMiddleware(
                ToolOutputConfig(
                    enabled=True,
                    externalize_min_chars=12000,
                    elide_superseded_writes=True,
                    superseded_write_min_chars=1000,
                    keep_recent_writes=1,
                )
            ),
            ToolErrorHandlingMiddleware(),
        ],
        "naive_per_turn_prune": lambda: [
            ToolOutputBudgetMiddleware(ToolOutputConfig(enabled=True, externalize_min_chars=12000, elide_superseded_writes=False)),
            _NaivePerTurnPruneMiddleware(keep_recent_messages=6, min_chars=1200, edge_chars=240),
            ToolErrorHandlingMiddleware(),
        ],
    }
    if extra_arms:
        arm_builders.update(extra_arms)

    arm_summaries: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []

    for arm_name, builder in arm_builders.items():
        arm_rows = [_run_b1_arm(case, arm_name, builder(), spec) for case in scenarios]
        all_rows.extend(arm_rows)
        tot_in = sum(r["total_input_tokens"] for r in arm_rows)
        tot_hit = sum(r["total_cache_read_tokens"] for r in arm_rows)
        tot_cost = sum(r["total_effective_cost_cny"] for r in arm_rows)
        tot_busts = sum(r["cache_bust_count"] for r in arm_rows)
        arm_summaries[arm_name] = {
            "cases": len(arm_rows),
            "total_input_tokens": tot_in,
            "total_cache_read_tokens": tot_hit,
            "overall_cache_hit_rate": round(tot_hit / tot_in, 4) if tot_in else 0.0,
            "total_effective_cost_cny": round(tot_cost, 6),
            "total_cache_busts": tot_busts,
        }

    return {
        "suite": "b1_prompt_cache_economics",
        "pricing": {
            "currency": spec.currency,
            "input_per_million": spec.input_per_million,
            "input_cache_hit_per_million": spec.input_cache_hit_per_million,
            "output_per_million": spec.output_per_million,
        },
        "arms": arm_summaries,
        "cases": all_rows,
    }


def run_offline_benchmark(
    *,
    label: str = "v0-baseline",
    loop_middleware_factory: Callable[[], LoopDetectionMiddleware] | None = None,
    tool_cache_middleware_factory: Callable[[], AgentMiddleware[AgentState]] | None = None,
    extra_b1_arms: dict[str, Callable[[], list[AgentMiddleware]]] | None = None,
    pricing: PricingSpec | None = None,
) -> dict[str, Any]:
    """Execute the full deterministic offline Module B benchmark suite."""
    return {
        "provenance": {
            "label": label,
            "mode": "offline_synthetic",
            "synthetic": True,
            "fixed_clock": FIXED_CLOCK_ISO,
            "dataset_version": DATASET_VERSION,
            "dataset_sha256": dataset_sha256(),
            "git_revision": _git_revision(),
            "python_version": platform.python_version(),
            "deerflow_harness_version": _package_version("deerflow-harness"),
            "deerflow_extension_api_version": _package_version("deerflow-extension-api"),
        },
        "b1_prompt_cache": run_b1_suite(extra_arms=extra_b1_arms, pricing=pricing),
        "b2_loop_stagnation": run_b2_suite(loop_middleware_factory=loop_middleware_factory),
        "b3_tool_result_cache": run_b3_suite(tool_cache_middleware_factory=tool_cache_middleware_factory),
    }
