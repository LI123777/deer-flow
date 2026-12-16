"""Offline deterministic tests for scripts.benchmark.middleware_efficiency."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from scripts.benchmark.middleware_efficiency.metrics import (
    DeepSeekPrefixCacheSimulator,
    PricingSpec,
    compute_effective_cost,
)
from scripts.benchmark.middleware_efficiency.report import render_markdown_report
from scripts.benchmark.middleware_efficiency.runner import run_offline_benchmark
from scripts.benchmark.middleware_efficiency.scenarios import DATASET_VERSION, dataset_sha256

pytestmark = pytest.mark.benchmark


@pytest.mark.benchmark
def test_prefix_cache_simulator_detects_cache_bust_and_pricing_penalty() -> None:
    pricing = PricingSpec(
        currency="CNY",
        input_per_million=2.0,
        input_cache_hit_per_million=0.2,
        output_per_million=3.0,
    )
    sim = DeepSeekPrefixCacheSimulator(pricing=pricing, block_size_tokens=64, default_output_tokens=100)

    sys_msg = SystemMessage(content="S" * 4000)
    u1 = HumanMessage(content="Analyze the system.")
    a1 = AIMessage(content="", tool_calls=[{"id": "c1", "name": "read_file", "args": {"path": "a.py"}}])
    t1_full = ToolMessage(content="X" * 4000, tool_call_id="c1", name="read_file")
    t1_mutated = ToolMessage(content="X" * 500 + "\n[pruned]\n" + "X" * 500, tool_call_id="c1", name="read_file")
    a2 = AIMessage(content="Observed file a.py.")
    u2 = HumanMessage(content="Now check b.py.")
    a3 = AIMessage(content="Checked b.py.")
    u3 = HumanMessage(content="Summarize.")

    append_only = sim.evaluate_trace(
        [
            [sys_msg, u1],
            [sys_msg, u1, a1, t1_full],
            [sys_msg, u1, a1, t1_full, a2, u2],
            [sys_msg, u1, a1, t1_full, a2, u2, a3, u3],
        ]
    )
    busted = sim.evaluate_trace(
        [
            [sys_msg, u1],
            [sys_msg, u1, a1, t1_full],
            [sys_msg, u1, a1, t1_full, a2, u2],
            [sys_msg, u1, a1, t1_mutated, a2, u2, a3, u3],
        ]
    )

    assert append_only.cache_bust_count == 0
    assert busted.cache_bust_count == 1
    assert busted.cache_bust_turns == [4]
    assert busted.per_turn[-1]["first_diverged_index"] == 3
    assert append_only.per_turn[-1]["cache_hit_rate"] > busted.per_turn[-1]["cache_hit_rate"]
    assert compute_effective_cost(input_tokens=1000, cache_read_tokens=1000, output_tokens=0, pricing=pricing) == pytest.approx(0.0002)


@pytest.mark.benchmark
def test_offline_v0_baseline_is_deterministic_and_surfaces_real_gaps() -> None:
    first = run_offline_benchmark(label="v0-baseline")
    second = run_offline_benchmark(label="v0-baseline")

    assert first == second
    assert first["provenance"]["synthetic"] is True
    assert first["provenance"]["dataset_version"] == DATASET_VERSION
    assert first["provenance"]["dataset_sha256"] == dataset_sha256()

    # B1: Turn-2 cache-bust fix keeps vanilla_baseline at 0 busts, while naive per-turn
    # pruning busts the prefix every turn and raises effective CNY cost despite ~50% fewer tokens.
    b1_arms = first["b1_prompt_cache"]["arms"]
    assert b1_arms["vanilla_baseline"]["total_cache_busts"] == 0
    assert b1_arms["naive_per_turn_prune"]["total_cache_busts"] > b1_arms["vanilla_baseline"]["total_cache_busts"]
    assert b1_arms["naive_per_turn_prune"]["total_input_tokens"] < b1_arms["vanilla_baseline"]["total_input_tokens"]
    assert b1_arms["naive_per_turn_prune"]["overall_cache_hit_rate"] < b1_arms["vanilla_baseline"]["overall_cache_hit_rate"]
    assert b1_arms["naive_per_turn_prune"]["total_effective_cost_cny"] > b1_arms["vanilla_baseline"]["total_effective_cost_cny"]

    # B2: Upgraded LoopDetectionMiddleware catches 100% of stagnation loops (exact, ping-pong,
    # jitter) with 0% false positives on legitimate pagination, batch search, and iterative debugging.
    b2 = first["b2_loop_stagnation"]
    by_id = {row["case_id"]: row for row in b2["cases"]}
    assert by_id["b2_exact_bash_loop"]["hard_stopped"] is True
    assert by_id["b2_exact_bash_loop"]["warn_turn"] == 4
    assert by_id["b2_jitter_search_queries"]["hard_stopped"] is True
    assert by_id["b2_jitter_bash_same_error"]["hard_stopped"] is True
    assert by_id["b2_fp_legit_file_pagination"]["warned"] is False
    assert by_id["b2_fp_legit_iterative_fix"]["warned"] is False
    assert b2["stagnation_caught"] == b2["stagnation_cases_total"]
    assert b2["false_positives"] == 0

    # B3: Vanilla has 0% tool result cache hit rate and 0 stale reads
    b3 = first["b3_tool_result_cache"]
    assert b3["total_cache_hits"] == 0
    assert b3["total_stale_reads"] == 0

    md = render_markdown_report(first)
    assert "Middleware Efficiency Benchmark Report" in md
    assert "naive_per_turn_prune" in md


@pytest.mark.benchmark
def test_repo_audit_e2e_offline_three_arm_ablation() -> None:
    from scripts.benchmark.middleware_efficiency.repo_audit_e2e import (
        render_e2e_markdown,
        run_offline_e2e_ablation,
    )

    report = run_offline_e2e_ablation()
    arms = report["arms"]
    arm_a = arms["vanilla_qwen_plus"]
    arm_b = arms["full_stack_qwen_plus"]
    arm_c = arms["full_stack_tiered"]

    # Every arm passes real pytest on disk after fixing both bugs.
    for arm in (arm_a, arm_b, arm_c):
        assert arm["tests_passed_on_disk"] is True
        assert arm["stale_read"] is False
        assert arm["b2_fixer_false_positive"] is False
        assert arm["board_summary"]["by_status"]["verified"] == 2
        assert arm["board_summary"]["by_status"]["blocked"] == 1

    # Full stack cuts backend tool execs via B3 cross-subagent cache + B2 trap hard-stop & blackboard.
    assert arm_b["total_backend_execs"] < arm_a["total_backend_execs"]
    assert arm_b["b3_cache_hits"] + arm_b["b3_coalesced_hits"] >= 2
    assert arm_b["b2_trap_hard_stopped"] is True
    assert arm_b["blackboard_advisories_shared"] >= 1
    assert arm_b["b1_breakpoints_emitted"] is True

    # Tiered model routing (Arm C) lowers effective cost strictly below single-model full stack (Arm B) and vanilla (Arm A).
    assert arm_c["simulated_effective_cost_cny"] < arm_b["simulated_effective_cost_cny"] < arm_a["simulated_effective_cost_cny"]

    md = render_e2e_markdown(report)
    assert "vanilla_qwen_plus" in md
    assert "full_stack_tiered" in md


@pytest.mark.benchmark
def test_redis_stress_bench_inprocess_smoke() -> None:
    from scripts.benchmark.middleware_efficiency.redis_stress_bench import (
        render_markdown,
        run_inprocess_smoke,
    )

    report = run_inprocess_smoke()
    assert report["write_barrier_stress"]["stale_reads"] == 0
    assert report["write_barrier_stress"]["total_reads"] > 0
    assert report["fail_open"]["fail_open_ok"] is True

    md = render_markdown(report)
    assert "Redis Multi-Process Atomic Lua Stress Benchmark" in md


@pytest.mark.benchmark
def test_repo_scale_bench_ast_and_sqlite_wal() -> None:
    from pathlib import Path

    from scripts.benchmark.middleware_efficiency.repo_scale_bench import (
        render_markdown,
        run_scale_benchmark,
    )

    repo_root = Path(__file__).resolve().parents[2]
    report = run_scale_benchmark(repo_root, max_files=40)
    assert report["ast_scanner_scale"]["total_python_files"] == 40
    assert report["sqlite_wal_concurrency"]["exact_one_winner_all_items"] is True
    assert report["sqlite_wal_concurrency"]["duplicate_claims"] == 0
    assert report["sqlite_wal_concurrency"]["sqlite_errors"] == 0
    assert report["sqlite_wal_concurrency"]["gate_rejected_failing_test"] is True
    assert report["sqlite_wal_concurrency"]["gate_accepted_passing_test"] is True

    md = render_markdown(report)
    assert "Repo-Auditor Real Production Scale" in md
