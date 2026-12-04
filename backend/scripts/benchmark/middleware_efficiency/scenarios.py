"""Deterministic synthetic scenarios for Module B middleware efficiency benchmarking.

All cases in this module are explicitly labeled synthetic fixtures. They exercise
real DeerFlow middlewares and LangChain agent graphs without network calls or
provider credentials.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Literal

DATASET_VERSION = "middleware-efficiency-synthetic-v1"


@dataclass(frozen=True)
class LoopScenario:
    """Synthetic scenario testing loop/stagnation detection vs false-positive guards."""

    case_id: str
    category: Literal["exact_loop", "pingpong_cycle", "jitter_stagnation", "legitimate_work"]
    synthetic: bool
    expect_intervention: bool
    description: str
    scripted_calls: list[dict[str, Any]]
    # Scripted tool outcomes parallel to scripted_calls: {"content": str, "status": "success"|"error", "mutate_file"?: bool}
    scripted_outcomes: list[dict[str, Any]]


@dataclass(frozen=True)
class ToolCacheScenario:
    """Synthetic scenario testing read-only tool deduplication and write-invalidation safety."""

    case_id: str
    category: Literal["dedup_web", "dedup_subagent", "dedup_file", "write_invalidation", "bash_invalidation", "error_bypass"]
    synthetic: bool
    description: str
    # Sequence of tool calls across turns/subagents:
    # {"actor": "lead"|"subagent_1"|"subagent_2", "tool": str, "args": dict, "mock_output": str, "status": "success"|"error", "expect_content": str}
    operations: list[dict[str, Any]]
    expected_min_cache_hits_with_b3: int
    must_never_return_stale: bool = True


@dataclass(frozen=True)
class ContextTrajectoryScenario:
    """Synthetic multi-turn research/coding trajectory for B1 prompt-cache economics."""

    case_id: str
    synthetic: bool
    description: str
    system_prompt_chars: int
    turn_specs: list[dict[str, Any]]


def build_b2_scenarios() -> list[LoopScenario]:
    """10 deterministic B2 cases: 6 stagnation loops (2 exact, 2 ping-pong, 2 jitter) + 4 false-positive guards."""
    return [
        # --- True-positive stagnation cases ---
        LoopScenario(
            case_id="b2_exact_bash_loop",
            category="exact_loop",
            synthetic=True,
            expect_intervention=True,
            description="Identical failing bash command repeated 8 times.",
            scripted_calls=[{"name": "bash", "args": {"command": "pytest tests/test_core.py -q"}} for _ in range(8)],
            scripted_outcomes=[{"content": "AssertionError: expected 200 got 500\nExit Code: 1", "status": "error"} for _ in range(8)],
        ),
        LoopScenario(
            case_id="b2_exact_search_loop",
            category="exact_loop",
            synthetic=True,
            expect_intervention=True,
            description="Identical web_search query returning unchanged snippet 8 times.",
            scripted_calls=[{"name": "web_search", "args": {"query": "deerflow 2.0 benchmark"}} for _ in range(8)],
            scripted_outcomes=[{"content": "No new results found for query.", "status": "success"} for _ in range(8)],
        ),
        LoopScenario(
            case_id="b2_pingpong_edit_test_k2",
            category="pingpong_cycle",
            synthetic=True,
            expect_intervention=True,
            description="Period-2 ping-pong cycle: str_replace -> failing bash -> str_replace -> same failing bash.",
            scripted_calls=[
                {"name": "str_replace", "args": {"path": "/mnt/user-data/workspace/app.py", "old_str": "x = 1", "new_str": "x = 2"}},
                {"name": "bash", "args": {"command": "pytest tests/test_app.py"}},
                {"name": "str_replace", "args": {"path": "/mnt/user-data/workspace/app.py", "old_str": "x = 2", "new_str": "x = 1"}},
                {"name": "bash", "args": {"command": "pytest tests/test_app.py"}},
                {"name": "str_replace", "args": {"path": "/mnt/user-data/workspace/app.py", "old_str": "x = 1", "new_str": "x = 2"}},
                {"name": "bash", "args": {"command": "pytest tests/test_app.py"}},
                {"name": "str_replace", "args": {"path": "/mnt/user-data/workspace/app.py", "old_str": "x = 2", "new_str": "x = 1"}},
                {"name": "bash", "args": {"command": "pytest tests/test_app.py"}},
                {"name": "str_replace", "args": {"path": "/mnt/user-data/workspace/app.py", "old_str": "x = 1", "new_str": "x = 2"}},
                {"name": "bash", "args": {"command": "pytest tests/test_app.py"}},
            ],
            scripted_outcomes=[
                {"content": "Updated /mnt/user-data/workspace/app.py", "status": "success"},
                {"content": "FAILED test_app.py::test_sum - TypeError: unsupported operand\nExit Code: 1", "status": "error"},
                {"content": "Updated /mnt/user-data/workspace/app.py", "status": "success"},
                {"content": "FAILED test_app.py::test_sum - TypeError: unsupported operand\nExit Code: 1", "status": "error"},
                {"content": "Updated /mnt/user-data/workspace/app.py", "status": "success"},
                {"content": "FAILED test_app.py::test_sum - TypeError: unsupported operand\nExit Code: 1", "status": "error"},
                {"content": "Updated /mnt/user-data/workspace/app.py", "status": "success"},
                {"content": "FAILED test_app.py::test_sum - TypeError: unsupported operand\nExit Code: 1", "status": "error"},
                {"content": "Updated /mnt/user-data/workspace/app.py", "status": "success"},
                {"content": "FAILED test_app.py::test_sum - TypeError: unsupported operand\nExit Code: 1", "status": "error"},
            ],
        ),
        LoopScenario(
            case_id="b2_pingpong_search_fetch_k2",
            category="pingpong_cycle",
            synthetic=True,
            expect_intervention=True,
            description="Period-2 ping-pong cycle: web_search -> 403 web_fetch repeated 5 cycles.",
            scripted_calls=[
                call
                for _ in range(5)
                for call in (
                    {"name": "web_search", "args": {"query": "internal pricing pdf"}},
                    {"name": "web_fetch", "args": {"url": "https://example.com/private/pricing.pdf"}},
                )
            ],
            scripted_outcomes=[
                outcome
                for _ in range(5)
                for outcome in (
                    {"content": "Top hit: https://example.com/private/pricing.pdf", "status": "success"},
                    {"content": "Error: HTTP 403 Forbidden", "status": "error"},
                )
            ],
        ),
        LoopScenario(
            case_id="b2_jitter_search_queries",
            category="jitter_stagnation",
            synthetic=True,
            expect_intervention=True,
            description="Slightly reworded web_search queries repeatedly returning empty/error results.",
            scripted_calls=[
                {"name": "web_search", "args": {"query": "deerflow middleware prefix cache benchmark"}},
                {"name": "web_search", "args": {"query": "deerflow middleware prefix cache benchmarks"}},
                {"name": "web_search", "args": {"query": "deerflow middlewares prefix cache benchmark"}},
                {"name": "web_search", "args": {"query": "deerflow 2.0 middleware prefix cache benchmark"}},
                {"name": "web_search", "args": {"query": "deerflow middleware prefix caching benchmark"}},
                {"name": "web_search", "args": {"query": "deerflow middleware prefix cache benchmark report"}},
                {"name": "web_search", "args": {"query": "deerflow middleware prefix cache benchmark stats"}},
                {"name": "web_search", "args": {"query": "deerflow middleware prefix cache benchmark results"}},
            ],
            scripted_outcomes=[{"content": "Error: search returned 0 results", "status": "error"} for _ in range(8)],
        ),
        LoopScenario(
            case_id="b2_jitter_bash_same_error",
            category="jitter_stagnation",
            synthetic=True,
            expect_intervention=True,
            description="Slightly tweaked bash flags repeatedly hitting identical ModuleNotFoundError.",
            scripted_calls=[
                {"name": "bash", "args": {"command": "pytest tests/test_cache.py"}},
                {"name": "bash", "args": {"command": "pytest tests/test_cache.py -q"}},
                {"name": "bash", "args": {"command": "pytest tests/test_cache.py -v"}},
                {"name": "bash", "args": {"command": "pytest tests/test_cache.py -vv"}},
                {"name": "bash", "args": {"command": "pytest tests/test_cache.py -s"}},
                {"name": "bash", "args": {"command": "pytest tests/test_cache.py --tb=short"}},
                {"name": "bash", "args": {"command": "pytest tests/test_cache.py --tb=line"}},
                {"name": "bash", "args": {"command": "pytest tests/test_cache.py -x"}},
            ],
            scripted_outcomes=[{"content": "ModuleNotFoundError: No module named 'missing_pkg'\nExit Code: 2", "status": "error"} for _ in range(8)],
        ),
        # --- False-positive guard cases (legitimate multi-step progress) ---
        LoopScenario(
            case_id="b2_fp_legit_file_pagination",
            category="legitimate_work",
            synthetic=True,
            expect_intervention=False,
            description="Legitimate sequential read_file pagination across 6 non-overlapping line ranges.",
            scripted_calls=[{"name": "read_file", "args": {"path": "/mnt/user-data/workspace/big.py", "start_line": i * 40 + 1, "end_line": (i + 1) * 40}} for i in range(6)],
            scripted_outcomes=[{"content": f"Lines {i * 40 + 1}..{(i + 1) * 40}: unique implementation block {i}", "status": "success"} for i in range(6)],
        ),
        LoopScenario(
            case_id="b2_fp_legit_batch_search",
            category="legitimate_work",
            synthetic=True,
            expect_intervention=False,
            description="Legitimate multi-topic research with 6 distinct queries returning distinct data.",
            scripted_calls=[
                {"name": "web_search", "args": {"query": q}}
                for q in [
                    "DeepSeek V3 KV cache pricing 2026",
                    "LangGraph checkpointer SQLite WAL benchmark",
                    "Anthropic prompt caching breakpoint rules",
                    "OpenTelemetry GenAI semantic conventions",
                    "Docker container cold start prewarming",
                    "Pydantic v2 validation throughput",
                ]
            ],
            scripted_outcomes=[{"content": f"Detailed research findings for topic #{i}: unique metrics and citations.", "status": "success"} for i in range(6)],
        ),
        LoopScenario(
            case_id="b2_fp_legit_iterative_fix",
            category="legitimate_work",
            synthetic=True,
            expect_intervention=False,
            description="Legitimate debug cycle where each edit resolves one error and progresses to a different error then passes.",
            scripted_calls=[
                {"name": "bash", "args": {"command": "pytest tests/test_api.py"}},
                {"name": "str_replace", "args": {"path": "/mnt/user-data/workspace/api.py", "old_str": "a", "new_str": "b"}},
                {"name": "bash", "args": {"command": "pytest tests/test_api.py"}},
                {"name": "str_replace", "args": {"path": "/mnt/user-data/workspace/api.py", "old_str": "c", "new_str": "d"}},
                {"name": "bash", "args": {"command": "pytest tests/test_api.py"}},
            ],
            scripted_outcomes=[
                {"content": "ImportError: cannot import name 'Router'\nExit Code: 1", "status": "error"},
                {"content": "Updated /mnt/user-data/workspace/api.py", "status": "success"},
                {"content": "AssertionError: status 404 != 200\nExit Code: 1", "status": "error"},
                {"content": "Updated /mnt/user-data/workspace/api.py", "status": "success"},
                {"content": "5 passed in 0.42s\nExit Code: 0", "status": "success"},
            ],
        ),
        LoopScenario(
            case_id="b2_fp_legit_reread_after_write",
            category="legitimate_work",
            synthetic=True,
            expect_intervention=False,
            description="Legitimate read -> write -> read -> write -> read where file contents change each time.",
            scripted_calls=[
                {"name": "read_file", "args": {"path": "/mnt/user-data/workspace/notes.md"}},
                {"name": "write_file", "args": {"path": "/mnt/user-data/workspace/notes.md", "content": "Draft v2"}},
                {"name": "read_file", "args": {"path": "/mnt/user-data/workspace/notes.md"}},
                {"name": "write_file", "args": {"path": "/mnt/user-data/workspace/notes.md", "content": "Draft v3"}},
                {"name": "read_file", "args": {"path": "/mnt/user-data/workspace/notes.md"}},
            ],
            scripted_outcomes=[
                {"content": "Draft v1", "status": "success"},
                {"content": "Wrote notes.md", "status": "success"},
                {"content": "Draft v2", "status": "success"},
                {"content": "Wrote notes.md", "status": "success"},
                {"content": "Draft v3", "status": "success"},
            ],
        ),
    ]


def build_b3_scenarios() -> list[ToolCacheScenario]:
    """6 deterministic B3 cases covering dedup gains and write/error invalidation safety."""
    return [
        ToolCacheScenario(
            case_id="b3_repeat_web_search_same_thread",
            category="dedup_web",
            synthetic=True,
            description="6 web_search calls with 3 normalized duplicate queries (whitespace/case variants).",
            operations=[
                {"actor": "lead", "tool": "web_search", "args": {"query": "DeepSeek prompt caching"}, "mock_output": "res-deepseek", "status": "success", "expect_content": "res-deepseek"},
                {"actor": "lead", "tool": "web_search", "args": {"query": "LangGraph checkpointing"}, "mock_output": "res-langgraph", "status": "success", "expect_content": "res-langgraph"},
                {"actor": "lead", "tool": "web_search", "args": {"query": "  deepseek   prompt caching "}, "mock_output": "res-deepseek", "status": "success", "expect_content": "res-deepseek"},
                {"actor": "lead", "tool": "web_search", "args": {"query": "DeerFlow middleware"}, "mock_output": "res-deerflow", "status": "success", "expect_content": "res-deerflow"},
                {"actor": "lead", "tool": "web_search", "args": {"query": "DEEPSEEK PROMPT CACHING"}, "mock_output": "res-deepseek", "status": "success", "expect_content": "res-deepseek"},
                {"actor": "lead", "tool": "web_search", "args": {"query": "langgraph checkpointing"}, "mock_output": "res-langgraph", "status": "success", "expect_content": "res-langgraph"},
            ],
            expected_min_cache_hits_with_b3=3,
        ),
        ToolCacheScenario(
            case_id="b3_repeat_web_fetch_subagents",
            category="dedup_subagent",
            synthetic=True,
            description="Lead + 2 subagents sharing a thread fetch overlapping URLs (8 calls, 4 duplicates).",
            operations=[
                {"actor": "lead", "tool": "web_fetch", "args": {"url": "https://docs.example.com/a"}, "mock_output": "page-a", "status": "success", "expect_content": "page-a"},
                {"actor": "subagent_1", "tool": "web_fetch", "args": {"url": "https://docs.example.com/a/"}, "mock_output": "page-a", "status": "success", "expect_content": "page-a"},
                {"actor": "subagent_1", "tool": "web_fetch", "args": {"url": "https://docs.example.com/b"}, "mock_output": "page-b", "status": "success", "expect_content": "page-b"},
                {"actor": "subagent_2", "tool": "web_fetch", "args": {"url": "https://docs.example.com/a"}, "mock_output": "page-a", "status": "success", "expect_content": "page-a"},
                {"actor": "subagent_2", "tool": "web_fetch", "args": {"url": "https://docs.example.com/b"}, "mock_output": "page-b", "status": "success", "expect_content": "page-b"},
                {"actor": "subagent_2", "tool": "web_fetch", "args": {"url": "https://docs.example.com/c"}, "mock_output": "page-c", "status": "success", "expect_content": "page-c"},
                {"actor": "lead", "tool": "web_fetch", "args": {"url": "https://docs.example.com/c"}, "mock_output": "page-c", "status": "success", "expect_content": "page-c"},
                {"actor": "lead", "tool": "web_fetch", "args": {"url": "https://docs.example.com/d"}, "mock_output": "page-d", "status": "success", "expect_content": "page-d"},
            ],
            expected_min_cache_hits_with_b3=4,
        ),
        ToolCacheScenario(
            case_id="b3_repeat_read_file_across_turns",
            category="dedup_file",
            synthetic=True,
            description="Repeated read_file on unchanged workspace files across turns (7 calls, 4 duplicates).",
            operations=[
                {"actor": "lead", "tool": "read_file", "args": {"path": "/mnt/user-data/workspace/config.py", "start_line": 1, "end_line": 80}, "mock_output": "cfg-v1", "status": "success", "expect_content": "cfg-v1"},
                {"actor": "lead", "tool": "read_file", "args": {"path": "/mnt/user-data/workspace/main.py", "start_line": 1, "end_line": 80}, "mock_output": "main-v1", "status": "success", "expect_content": "main-v1"},
                {"actor": "subagent_1", "tool": "read_file", "args": {"path": "/mnt/user-data/workspace/config.py", "start_line": 1, "end_line": 80}, "mock_output": "cfg-v1", "status": "success", "expect_content": "cfg-v1"},
                {"actor": "lead", "tool": "grep", "args": {"path": "/mnt/user-data/workspace", "pattern": "AppConfig"}, "mock_output": "config.py:10", "status": "success", "expect_content": "config.py:10"},
                {"actor": "subagent_2", "tool": "read_file", "args": {"path": "/mnt/user-data/workspace/main.py", "start_line": 1, "end_line": 80}, "mock_output": "main-v1", "status": "success", "expect_content": "main-v1"},
                {"actor": "lead", "tool": "grep", "args": {"path": "/mnt/user-data/workspace", "pattern": "AppConfig"}, "mock_output": "config.py:10", "status": "success", "expect_content": "config.py:10"},
                {"actor": "lead", "tool": "read_file", "args": {"path": "/mnt/user-data/workspace/config.py", "start_line": 1, "end_line": 80}, "mock_output": "cfg-v1", "status": "success", "expect_content": "cfg-v1"},
            ],
            expected_min_cache_hits_with_b3=4,
        ),
        ToolCacheScenario(
            case_id="b3_write_invalidation_safety",
            category="write_invalidation",
            synthetic=True,
            description="read_file -> write_file(same path) -> read_file must return v2 (never stale v1).",
            operations=[
                {"actor": "lead", "tool": "read_file", "args": {"path": "/mnt/user-data/workspace/a.py"}, "mock_output": "version=1", "status": "success", "expect_content": "version=1"},
                {"actor": "lead", "tool": "write_file", "args": {"path": "/mnt/user-data/workspace/a.py", "content": "version=2"}, "mock_output": "OK", "status": "success", "expect_content": "OK"},
                {"actor": "lead", "tool": "read_file", "args": {"path": "/mnt/user-data/workspace/a.py"}, "mock_output": "version=2", "status": "success", "expect_content": "version=2"},
            ],
            expected_min_cache_hits_with_b3=0,
        ),
        ToolCacheScenario(
            case_id="b3_bash_invalidation_safety",
            category="bash_invalidation",
            synthetic=True,
            description="read_file -> bash(mutates workspace) -> read_file must return fresh v2.",
            operations=[
                {"actor": "lead", "tool": "read_file", "args": {"path": "/mnt/user-data/workspace/out.txt"}, "mock_output": "old-out", "status": "success", "expect_content": "old-out"},
                {"actor": "lead", "tool": "bash", "args": {"command": "echo new-out > /mnt/user-data/workspace/out.txt"}, "mock_output": "Exit Code: 0", "status": "success", "expect_content": "Exit Code: 0"},
                {"actor": "lead", "tool": "read_file", "args": {"path": "/mnt/user-data/workspace/out.txt"}, "mock_output": "new-out", "status": "success", "expect_content": "new-out"},
            ],
            expected_min_cache_hits_with_b3=0,
        ),
        ToolCacheScenario(
            case_id="b3_error_result_never_cached",
            category="error_bypass",
            synthetic=True,
            description="Failed web_fetch must not be cached; subsequent retry must execute and return success.",
            operations=[
                {"actor": "lead", "tool": "web_fetch", "args": {"url": "https://flaky.example.com/doc"}, "mock_output": "Error: HTTP 503", "status": "error", "expect_content": "Error: HTTP 503"},
                {"actor": "lead", "tool": "web_fetch", "args": {"url": "https://flaky.example.com/doc"}, "mock_output": "doc-recovered", "status": "success", "expect_content": "doc-recovered"},
                {"actor": "lead", "tool": "web_fetch", "args": {"url": "https://flaky.example.com/doc"}, "mock_output": "doc-recovered", "status": "success", "expect_content": "doc-recovered"},
            ],
            expected_min_cache_hits_with_b3=1,
        ),
    ]


def build_b1_scenarios() -> list[ContextTrajectoryScenario]:
    """6 long-horizon synthetic trajectories (12–40 turns) with bulky read/write tool outputs.

    The 32- and 40-turn cases exist because the amortization rule can only pay
    off when enough turns remain after an epoch compaction. A 12-16 turn case
    compacts late and then has too little horizon left to repay the one-time
    prefix rebuild, so it measures the forced-prune ceiling rather than the
    amortized strategy.
    """

    def _make_long_turns(n_turns: int, payload_chars: int, write_every: int = 0) -> list[dict[str, Any]]:
        """Long-horizon shaping: read/grep per turn plus optional periodic draft writes."""
        specs: list[dict[str, Any]] = []
        for t in range(1, n_turns + 1):
            if write_every and t % write_every == 0:
                specs.append(
                    {
                        "turn": t,
                        "tool": "write_file",
                        "path": "/mnt/user-data/workspace/report.md",
                        "content_chars": payload_chars,
                    }
                )
            elif write_every and t > 1 and t % write_every == 1:
                specs.append(
                    {
                        "turn": t,
                        "tool": "read_file",
                        "path": "/mnt/user-data/workspace/report.md",
                        "result_chars": payload_chars,
                    }
                )
            else:
                specs.append(
                    {
                        "turn": t,
                        "tool": "read_file" if t % 2 == 0 else "grep",
                        "path": f"/mnt/user-data/workspace/chapter_{t}.md",
                        "result_chars": payload_chars,
                    }
                )
        return specs

    def _make_turns(n_turns: int, payload_chars: int, include_writes: bool) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
        for t in range(1, n_turns + 1):
            if include_writes and t in {3, 7, 11}:
                specs.append(
                    {
                        "turn": t,
                        "tool": "write_file",
                        "path": "/mnt/user-data/workspace/report.md",
                        "content_chars": payload_chars,
                    }
                )
            elif include_writes and t in {5, 9, 13}:
                specs.append(
                    {
                        "turn": t,
                        "tool": "read_file",
                        "path": "/mnt/user-data/workspace/report.md",
                        "result_chars": payload_chars,
                    }
                )
            else:
                specs.append(
                    {
                        "turn": t,
                        "tool": "read_file" if t % 2 == 0 else "grep",
                        "path": f"/mnt/user-data/workspace/module_{t}.py",
                        "result_chars": payload_chars,
                    }
                )
        return specs

    return [
        ContextTrajectoryScenario(
            case_id="b1_deep_research_12turns",
            synthetic=True,
            description="12-turn multi-file research session with 6KB read-only tool outputs per turn.",
            system_prompt_chars=7200,
            turn_specs=_make_turns(12, payload_chars=6000, include_writes=False),
        ),
        ContextTrajectoryScenario(
            case_id="b1_coding_refactor_14turns",
            synthetic=True,
            description="14-turn coding & iterative report drafting with repeated read/write on same file.",
            system_prompt_chars=7200,
            turn_specs=_make_turns(14, payload_chars=6500, include_writes=True),
        ),
        ContextTrajectoryScenario(
            case_id="b1_long_audit_16turns",
            synthetic=True,
            description="16-turn codebase audit accumulating heavy grep/read_file payloads (8KB/turn).",
            system_prompt_chars=8000,
            turn_specs=_make_turns(16, payload_chars=8000, include_writes=False),
        ),
        ContextTrajectoryScenario(
            case_id="b1_mixed_write_heavy_14turns",
            synthetic=True,
            description="14-turn iterative draft/read/revise loop highlighting #7319 elide_superseded_writes trade-off.",
            system_prompt_chars=8000,
            turn_specs=_make_turns(14, payload_chars=7500, include_writes=True),
        ),
        ContextTrajectoryScenario(
            case_id="b1_long_research_32turns",
            synthetic=True,
            description="32-turn deep research session (6KB read-only payload/turn) with a long amortization horizon.",
            system_prompt_chars=8000,
            turn_specs=_make_long_turns(32, payload_chars=6000),
        ),
        ContextTrajectoryScenario(
            case_id="b1_long_drafting_40turns",
            synthetic=True,
            description="40-turn drafting/audit trajectory (8KB/turn) with periodic draft writes every 8 turns.",
            system_prompt_chars=8000,
            turn_specs=_make_long_turns(40, payload_chars=8000, write_every=8),
        ),
    ]


def dataset_sha256() -> str:
    """Compute immutable SHA-256 fingerprint of all synthetic benchmark scenarios."""
    payload = {
        "version": DATASET_VERSION,
        "b1": [asdict(s) for s in build_b1_scenarios()],
        "b2": [asdict(s) for s in build_b2_scenarios()],
        "b3": [asdict(s) for s in build_b3_scenarios()],
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()
