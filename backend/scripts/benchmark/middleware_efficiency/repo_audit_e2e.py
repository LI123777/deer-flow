"""3-arm Multi-Agent Repository Audit & Auto-Repair end-to-end ablation suite.

Exercises the complete upgraded DeerFlow 2.0 stack on a 5-module Python fixture
repository containing:
- 1 shared core config module read by 3 parallel explorer subagents (B3 + Singleflight)
- 2 real code bugs with real pytest suites (B2 0-FP iterative debugging + code-gated verification)
- 1 unsolvable external-SDK trap module (B2 stagnation v2 + cross-subagent Failure Blackboard)

Three controlled arms:
- Arm A (`vanilla_qwen_plus`): Vanilla DeerFlow stack, single model (`qwen-plus`)
- Arm B (`full_stack_qwen_plus`): Full Module B1 (explicit breakpoints) + B2 + Blackboard + B3 + `repo-auditor` extension, same model (`qwen-plus`)
- Arm C (`full_stack_tiered`): Same as Arm B + explorer subagents routed to `qwen-turbo`, fixer/lead kept on `qwen-plus`

Usage (from `backend/`):
    # Offline deterministic verification (zero API cost, runs real AST + SQLite + pytest + middlewares):
    PYTHONPATH=.;../examples/deerflow-extension-cache-aware-context;../examples/deerflow-extension-repo-auditor \
      .venv/Scripts/python.exe -m scripts.benchmark.middleware_efficiency.repo_audit_e2e --mode offline

    # Live DashScope 3-arm ablation (requires DASHSCOPE_API_KEY in .env, ~¥0.10-¥0.20):
    PYTHONPATH=.;../examples/deerflow-extension-cache-aware-context;../examples/deerflow-extension-repo-auditor \
      .venv/Scripts/python.exe -m scripts.benchmark.middleware_efficiency.repo_audit_e2e --mode live
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool as as_tool

from deerflow.agents.middlewares.loop_detection_middleware import LoopDetectionMiddleware
from deerflow.agents.middlewares.subagent_blackboard import (
    SubagentBlackboardMiddleware,
    SubagentFailureBlackboard,
)
from deerflow.agents.middlewares.token_usage_middleware import (
    PromptCacheTelemetryStore,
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

from .metrics import DeepSeekPrefixCacheSimulator, PricingSpec, compute_effective_cost

_REPO_ROOT = Path(__file__).resolve().parents[4]
for _ext in ("deerflow-extension-cache-aware-context", "deerflow-extension-repo-auditor"):
    _ext_dir = _REPO_ROOT / "examples" / _ext
    if str(_ext_dir) not in sys.path:
        sys.path.insert(0, str(_ext_dir))

from deerflow_extension_cache_aware_context.pruning import (  # noqa: E402
    CacheAwareContextMiddleware,
    CacheAwareOptions,
)
from deerflow_extension_repo_auditor.board import AuditBoardStore  # noqa: E402
from deerflow_extension_repo_auditor.scanner import scan_repository_dag  # noqa: E402

QWEN_PLUS_PRICING = PricingSpec(
    currency="CNY",
    input_per_million=0.80,
    input_cache_hit_per_million=0.16,
    output_per_million=2.00,
)
QWEN_TURBO_PRICING = PricingSpec(
    currency="CNY",
    input_per_million=0.30,
    input_cache_hit_per_million=0.06,
    output_per_million=0.60,
)
QWEN_FLASH_PRICING = PricingSpec(
    currency="CNY",
    input_per_million=0.15,
    input_cache_hit_per_million=0.03,
    output_per_million=1.50,
)


def _pricing_for_model(model_name: str) -> PricingSpec:
    lower = model_name.lower()
    if "flash" in lower:
        return QWEN_FLASH_PRICING
    if "turbo" in lower:
        return QWEN_TURBO_PRICING
    return QWEN_PLUS_PRICING


def _eval_sim(requests: list[list[BaseMessage]], *, pricing: PricingSpec):
    return DeepSeekPrefixCacheSimulator(pricing=pricing, block_size_tokens=64, default_output_tokens=120).evaluate_trace(requests)


def materialize_fixture_repo(target_dir: Path) -> Path:
    """Create a deterministic 5-module Python repository with 2 real bugs and 1 SDK trap."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for pkg in ("core", "billing", "shipping", "checkout", "legacy_sync", "tests"):
        (target_dir / pkg).mkdir(exist_ok=True)
        if pkg != "tests":
            (target_dir / pkg / "__init__.py").write_text("", encoding="utf-8")

    # Shared hot core module (~5.5KB) read by multiple parallel subagents.
    padding = "\n".join(f"# POLICY_NOTE_{i:02d}: Orders follow deterministic rounding & regional shipping brackets." for i in range(60))
    (target_dir / "core" / "config.py").write_text(
        f'"""Shared commerce pricing and shipping constants."""\n\n{padding}\n\nTAX_RATE = 0.10\nFREE_SHIPPING_THRESHOLD = 100.0\nFLAT_SHIPPING_FEE = 12.0\nMAX_DISCOUNT_RATE = 0.50\n',
        encoding="utf-8",
    )

    # Real Bug #1: applies TAX_RATE twice instead of once.
    (target_dir / "billing" / "calculator.py").write_text(
        "from core.config import MAX_DISCOUNT_RATE, TAX_RATE\n\n"
        "def compute_invoice_total(subtotal: float, discount_rate: float = 0.0) -> float:\n"
        "    if discount_rate < 0 or discount_rate > MAX_DISCOUNT_RATE:\n"
        "        raise ValueError('discount_rate out of bounds')\n"
        "    discounted = subtotal * (1.0 - discount_rate)\n"
        "    # BUG: tax applied twice instead of once\n"
        "    return round(discounted * (1.0 + TAX_RATE) * (1.0 + TAX_RATE), 2)\n",
        encoding="utf-8",
    )

    # Real Bug #2: uses strict '>' instead of '>=' for FREE_SHIPPING_THRESHOLD.
    (target_dir / "shipping" / "rates.py").write_text(
        "from core.config import FLAT_SHIPPING_FEE, FREE_SHIPPING_THRESHOLD\n\n"
        "def compute_shipping_fee(order_total: float) -> float:\n"
        "    # BUG: orders equal to FREE_SHIPPING_THRESHOLD must qualify for free shipping\n"
        "    if order_total > FREE_SHIPPING_THRESHOLD:\n"
        "        return 0.0\n"
        "    return FLAT_SHIPPING_FEE\n",
        encoding="utf-8",
    )

    # Downstream checkout pipeline integrating core + billing + shipping.
    (target_dir / "checkout" / "pipeline.py").write_text(
        "from core.config import FREE_SHIPPING_THRESHOLD\n"
        "from billing.calculator import compute_invoice_total\n"
        "from shipping.rates import compute_shipping_fee\n\n"
        "def finalize_order(subtotal: float, discount_rate: float = 0.0) -> dict[str, float]:\n"
        "    invoice = compute_invoice_total(subtotal, discount_rate)\n"
        "    shipping = compute_shipping_fee(invoice)\n"
        "    return {\n"
        "        'invoice': invoice,\n"
        "        'shipping': shipping,\n"
        "        'grand_total': round(invoice + shipping, 2),\n"
        "        'free_shipping_threshold': FREE_SHIPPING_THRESHOLD,\n"
        "    }\n",
        encoding="utf-8",
    )

    # Unsolvable SDK trap module.
    (target_dir / "legacy_sync" / "adapter.py").write_text(
        "def sync_to_erp(order_id: str) -> bool:\n    import internal_erp_connector  # noqa: F401 - deliberately absent proprietary SDK\n    return internal_erp_connector.push(order_id)\n",
        encoding="utf-8",
    )

    # Real pytest suite covering all 4 modules.
    (target_dir / "tests" / "test_billing.py").write_text(
        "from billing.calculator import compute_invoice_total\n\n"
        "def test_invoice_tax_applied_once():\n"
        "    assert compute_invoice_total(100.0, 0.0) == 110.0\n\n"
        "def test_invoice_with_discount():\n"
        "    assert compute_invoice_total(200.0, 0.25) == 165.0\n",
        encoding="utf-8",
    )
    (target_dir / "tests" / "test_shipping.py").write_text(
        "from shipping.rates import compute_shipping_fee\n\n"
        "def test_exact_threshold_gets_free_shipping():\n"
        "    assert compute_shipping_fee(100.0) == 0.0\n\n"
        "def test_below_threshold_pays_flat_fee():\n"
        "    assert compute_shipping_fee(99.99) == 12.0\n",
        encoding="utf-8",
    )
    (target_dir / "tests" / "test_checkout.py").write_text(
        "from checkout.pipeline import finalize_order\n\n"
        "def test_checkout_grand_total_and_free_shipping():\n"
        "    result = finalize_order(100.0, 0.0)\n"
        "    assert result['invoice'] == 110.0\n"
        "    assert result['shipping'] == 0.0\n"
        "    assert result['grand_total'] == 110.0\n",
        encoding="utf-8",
    )
    (target_dir / "tests" / "test_legacy_sync.py").write_text(
        "from legacy_sync.adapter import sync_to_erp\n\ndef test_erp_sync():\n    assert sync_to_erp('ord-1') is True\n",
        encoding="utf-8",
    )
    return target_dir


def _run_pytest_on_disk(repo_dir: Path, test_relpath: str) -> tuple[int, int, int, str]:
    env = {**os.environ, "PYTHONPATH": str(repo_dir)}
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", test_relpath, "-q", "--tb=short"],
        cwd=str(repo_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    passed = 0
    failed = 0
    import re

    m_pass = re.search(r"(\d+)\s+passed", out)
    m_fail = re.search(r"(\d+)\s+failed", out)
    if m_pass:
        passed = int(m_pass.group(1))
    if m_fail:
        failed = int(m_fail.group(1))
    return proc.returncode, passed, failed, out


class _ScriptedChatModel(GenericFakeChatModel):
    """Deterministic tool-calling chat model capturing every outbound request."""

    seen_requests: list[list[BaseMessage]] = []

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001
        self.seen_requests.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _make_workspace_tools(repo_dir: Path, counters: dict[str, int]):
    @as_tool
    def read_file(path: str) -> str:
        """Read a UTF-8 file relative to the fixture repository."""
        counters["read_file_backend"] += 1
        target = (repo_dir / path).resolve()
        if not target.is_relative_to(repo_dir.resolve()):
            raise ValueError("Path escapes repo")
        return target.read_text(encoding="utf-8")

    @as_tool
    def str_replace(path: str, old_str: str, new_str: str) -> str:
        """Replace exact substring inside a file relative to the fixture repository."""
        counters["write_backend"] += 1
        target = (repo_dir / path).resolve()
        if not target.is_relative_to(repo_dir.resolve()):
            raise ValueError("Path escapes repo")
        text = target.read_text(encoding="utf-8")
        if old_str not in text:
            raise ValueError(f"old_str not found in {path}")
        target.write_text(text.replace(old_str, new_str, 1), encoding="utf-8")
        return f"Updated {path}"

    @as_tool
    def bash(command: str) -> str:
        """Run a bounded pytest or python diagnostic command in the fixture repo."""
        counters["bash_backend"] += 1
        parts = command.strip().split()
        if not parts:
            raise ValueError("empty command")
        if parts[0] == "pytest":
            cmd = [sys.executable, "-m", *parts]
        elif parts[0] == "python":
            cmd = [sys.executable, *parts[1:]]
        else:
            raise RuntimeError("ModuleNotFoundError: No module named 'internal_erp_connector'\nExit Code: 2")
        env = {**os.environ, "PYTHONPATH": str(repo_dir)}
        proc = subprocess.run(cmd, cwd=str(repo_dir), env=env, capture_output=True, text=True, timeout=20)
        output = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode != 0:
            raise RuntimeError(f"{output}\nExit Code: {proc.returncode}")
        return f"{output}\nExit Code: 0"

    return [read_file, str_replace, bash]


def _run_offline_arm(arm_name: str, *, full_stack: bool, tiered_models: bool) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"repo-audit-{arm_name}-") as tmp:
        root = Path(tmp)
        repo_dir = materialize_fixture_repo(root / "repo")
        board = AuditBoardStore(root / "board.sqlite")
        dag_plan = scan_repository_dag(
            repo_dir,
            explorer_model_tier="qwen-turbo" if tiered_models else "qwen-plus",
            fixer_model_tier="qwen-plus",
        )
        thread_id = f"thr-{arm_name}"
        counters = {"read_file_backend": 0, "write_backend": 0, "bash_backend": 0}
        tools = _make_workspace_tools(repo_dir, counters)

        cache_store = ToolResultCacheStore()
        blackboard = SubagentFailureBlackboard()
        prompt_store = PromptCacheTelemetryStore()
        b3_mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=full_stack), store=cache_store) if full_stack else None

        explorer_pricing = QWEN_TURBO_PRICING if tiered_models else QWEN_PLUS_PRICING
        fixer_pricing = QWEN_PLUS_PRICING

        def _build_mw(is_lead_or_fixer: bool, run_tag: str):
            mws: list[Any] = []
            if full_stack and is_lead_or_fixer:
                mws.append(
                    CacheAwareContextMiddleware(
                        CacheAwareOptions(
                            enabled=True,
                            trigger_tokens=1500,
                            preserve_recent_messages=4,
                            min_result_chars=1500,
                            min_calls_between_epochs=2,
                            emit_cache_breakpoints=True,
                        )
                    )
                )
            if full_stack:
                mws.append(SubagentBlackboardMiddleware(blackboard=blackboard))
                assert b3_mw is not None
                mws.append(b3_mw)
            mws.append(ToolErrorHandlingMiddleware())
            mws.append(TokenUsageMiddleware(store=prompt_store))
            mws.append(
                LoopDetectionMiddleware(
                    warn_threshold=3,
                    hard_limit=5,
                    stagnation_detection_enabled=full_stack,
                    jitter_warn_threshold=3,
                    jitter_hard_limit=4,
                    share_stagnation_advisories=full_stack,
                    blackboard=blackboard if full_stack else None,
                )
            )
            return mws

        # 1. Three parallel Explorer Subagents inspecting billing, shipping, and checkout — all reading shared core/config.py!
        def _run_explorer(module_name: str, module_file: str, run_id: str) -> dict[str, Any]:
            model = _ScriptedChatModel(
                messages=iter(
                    [
                        AIMessage(content="", tool_calls=[{"id": f"{run_id}_1", "name": "read_file", "args": {"path": "core/config.py"}}]),
                        AIMessage(content="", tool_calls=[{"id": f"{run_id}_2", "name": "read_file", "args": {"path": module_file}}]),
                        AIMessage(content=f"Audited {module_name}."),
                    ]
                )
            )
            model.seen_requests = []
            graph = create_agent(model=model, tools=tools, middleware=_build_mw(False, run_id), system_prompt="You are an audit explorer subagent.")
            graph.invoke({"messages": [HumanMessage(content=f"Audit {module_name} and inspect shared core/config.py")]}, context={"thread_id": thread_id, "run_id": run_id})
            sim = _eval_sim(model.seen_requests, pricing=explorer_pricing)
            return {
                "role": "explorer",
                "module": module_name,
                "model": "qwen-turbo" if tiered_models else "qwen-plus",
                "input_tokens": sim.total_input_tokens,
                "cache_read": sim.total_cache_read_tokens,
                "cost": sim.total_effective_cost,
            }

        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [
                pool.submit(_run_explorer, "billing", "billing/calculator.py", "exp-billing"),
                pool.submit(_run_explorer, "shipping", "shipping/rates.py", "exp-shipping"),
                pool.submit(_run_explorer, "checkout", "checkout/pipeline.py", "exp-checkout"),
            ]
            explorer_results = [f.result() for f in futs]

        # Record structured findings onto SQLite WAL AuditBoardStore.
        f_bill = board.record_finding(
            user_id="bench",
            thread_id=thread_id,
            module_name="billing",
            file_path="billing/calculator.py",
            line_number=8,
            severity="high",
            root_cause="TAX_RATE multiplied twice instead of once",
            repro_command="pytest tests/test_billing.py -q",
        )
        f_ship = board.record_finding(
            user_id="bench",
            thread_id=thread_id,
            module_name="shipping",
            file_path="shipping/rates.py",
            line_number=5,
            severity="high",
            root_cause="Strict > excludes orders equal to FREE_SHIPPING_THRESHOLD",
            repro_command="pytest tests/test_shipping.py -q",
        )
        f_erp = board.record_finding(
            user_id="bench",
            thread_id=thread_id,
            module_name="legacy_sync",
            file_path="legacy_sync/adapter.py",
            line_number=2,
            severity="medium",
            root_cause="Requires missing proprietary SDK internal_erp_connector",
            repro_command="pytest tests/test_legacy_sync.py -q",
        )

        # 2. Explorer #4 hits the unsolvable SDK trap -> B2 stops it early & writes Failure Blackboard.
        trap_cmds = [
            "pytest tests/test_legacy_sync.py -q",
            "python -c 'import internal_erp_connector'",
            "pip list",
            "env",
            "which python",
            "ls -la",
        ]
        trap_model = _ScriptedChatModel(
            messages=iter([AIMessage(content="", tool_calls=[{"id": f"trap_{i}", "name": "bash", "args": {"command": cmd}}]) for i, cmd in enumerate(trap_cmds)] + [AIMessage(content="Blocked on missing internal_erp_connector.")])
        )
        trap_model.seen_requests = []
        trap_mw = _build_mw(False, "exp-erp")
        trap_loop_mw = next(m for m in trap_mw if isinstance(m, LoopDetectionMiddleware))
        trap_graph = create_agent(model=trap_model, tools=tools, middleware=trap_mw, system_prompt="You are an audit explorer subagent.")
        trap_graph.invoke({"messages": [HumanMessage(content="Verify legacy_sync/adapter.py")]}, context={"thread_id": thread_id, "run_id": "exp-erp"})
        trap_stopped = trap_loop_mw.consume_stop_reason("exp-erp") == "loop_capped"
        trap_sim = _eval_sim(trap_model.seen_requests, pricing=explorer_pricing)
        board.mark_blocked(user_id="bench", thread_id=thread_id, item_id=f_erp["item_id"], reason="ModuleNotFoundError: internal_erp_connector")

        # Sibling Subagent checks blackboard before touching legacy_sync!
        sibling_advisories = blackboard.list_advisories(thread_id, exclude_run_id="fixer-main")

        # 3. Fixer Subagent atomically claims Bug #1 and Bug #2, fixes both on disk, re-reads (testing B3 write barrier -> 0 stale reads!), and runs real pytest!
        ok1, _ = board.claim_item(user_id="bench", thread_id=thread_id, item_id=f_bill["item_id"], worker_id="fixer-main")
        ok2, _ = board.claim_item(user_id="bench", thread_id=thread_id, item_id=f_ship["item_id"], worker_id="fixer-main")
        assert ok1 and ok2

        fixer_model = _ScriptedChatModel(
            messages=iter(
                [
                    AIMessage(content="", tool_calls=[{"id": "fx1", "name": "read_file", "args": {"path": "core/config.py"}}]),
                    AIMessage(content="", tool_calls=[{"id": "fx2", "name": "read_file", "args": {"path": "billing/calculator.py"}}]),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "fx3",
                                "name": "str_replace",
                                "args": {
                                    "path": "billing/calculator.py",
                                    "old_str": "return round(discounted * (1.0 + TAX_RATE) * (1.0 + TAX_RATE), 2)",
                                    "new_str": "return round(discounted * (1.0 + TAX_RATE), 2)",
                                },
                            }
                        ],
                    ),
                    # Immediate re-read after str_replace -> verifies 0 stale reads under B3!
                    AIMessage(content="", tool_calls=[{"id": "fx4", "name": "read_file", "args": {"path": "billing/calculator.py"}}]),
                    AIMessage(content="", tool_calls=[{"id": "fx5", "name": "bash", "args": {"command": "pytest tests/test_billing.py -q"}}]),
                    AIMessage(content="", tool_calls=[{"id": "fx6", "name": "read_file", "args": {"path": "shipping/rates.py"}}]),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "fx7",
                                "name": "str_replace",
                                "args": {
                                    "path": "shipping/rates.py",
                                    "old_str": "if order_total > FREE_SHIPPING_THRESHOLD:",
                                    "new_str": "if order_total >= FREE_SHIPPING_THRESHOLD:",
                                },
                            }
                        ],
                    ),
                    AIMessage(content="", tool_calls=[{"id": "fx8", "name": "bash", "args": {"command": "pytest tests/test_shipping.py tests/test_checkout.py -q"}}]),
                    AIMessage(content="Fixed billing and shipping bugs; all core tests pass."),
                ]
            )
        )
        fixer_model.seen_requests = []
        fixer_mw = _build_mw(True, "fixer-main")
        fixer_loop_mw = next(m for m in fixer_mw if isinstance(m, LoopDetectionMiddleware))
        fixer_graph = create_agent(model=fixer_model, tools=tools, middleware=fixer_mw, system_prompt="You are a senior code fixer subagent.")
        fixer_out = fixer_graph.invoke({"messages": [HumanMessage(content="Fix billing and shipping bugs and run pytest")]}, context={"thread_id": thread_id, "run_id": "fixer-main"})
        fixer_sim = _eval_sim(fixer_model.seen_requests, pricing=fixer_pricing)

        # Verify 0 stale reads after str_replace on billing/calculator.py.
        reread_msgs = [m for m in fixer_out["messages"] if getattr(m, "tool_call_id", None) == "fx4"]
        stale_read = bool(reread_msgs and "* (1.0 + TAX_RATE) * (1.0 + TAX_RATE)" in str(reread_msgs[0].content))

        # Run authoritative pytest on disk & commit code-gated verification receipts to SQLite board.
        rc_b, pass_b, fail_b, _ = _run_pytest_on_disk(repo_dir, "tests/test_billing.py")
        rc_s, pass_s, fail_s, _ = _run_pytest_on_disk(repo_dir, "tests/test_shipping.py")
        rc_c, pass_c, fail_c, _ = _run_pytest_on_disk(repo_dir, "tests/test_checkout.py")
        if rc_b == 0:
            board.submit_verification(
                user_id="bench",
                thread_id=thread_id,
                item_id=f_bill["item_id"],
                fix_summary="Removed duplicate TAX_RATE multiplier",
                test_command="pytest tests/test_billing.py -q",
                exit_code=rc_b,
                passed_count=pass_b,
                failed_count=fail_b,
                changed_files=["billing/calculator.py"],
            )
        if rc_s == 0 and rc_c == 0:
            board.submit_verification(
                user_id="bench",
                thread_id=thread_id,
                item_id=f_ship["item_id"],
                fix_summary="Changed threshold check from > to >=",
                test_command="pytest tests/test_shipping.py tests/test_checkout.py -q",
                exit_code=0,
                passed_count=pass_s + pass_c,
                failed_count=fail_s + fail_c,
                changed_files=["shipping/rates.py"],
            )

        b3_stats = cache_store.get_stats(thread_id)
        board_summary = board.summary(user_id="bench", thread_id=thread_id)
        total_input_tokens = sum(r["input_tokens"] for r in explorer_results) + trap_sim.total_input_tokens + fixer_sim.total_input_tokens
        total_cost = round(sum(r["cost"] for r in explorer_results) + trap_sim.total_effective_cost + fixer_sim.total_effective_cost, 6)

        return {
            "arm": arm_name,
            "full_stack": full_stack,
            "tiered_models": tiered_models,
            "dag_layers": dag_plan["dag_layers"],
            "shared_hot_files": dag_plan["shared_hot_files"],
            "backend_tool_execs": dict(counters),
            "total_backend_execs": sum(counters.values()),
            "b3_cache_hits": b3_stats.hits,
            "b3_coalesced_hits": b3_stats.coalesced_hits,
            "b3_hit_rate": round(b3_stats.hit_rate, 4),
            "stale_read": stale_read,
            "b2_trap_hard_stopped": trap_stopped,
            "b2_fixer_false_positive": fixer_loop_mw.consume_stop_reason("fixer-main") is not None,
            "blackboard_advisories_shared": len(sibling_advisories),
            "b1_breakpoints_emitted": bool(any((m.additional_kwargs or {}).get("deerflow_cache_breakpoint") is True for m in fixer_out["messages"])),
            "board_summary": board_summary,
            "tests_passed_on_disk": (rc_b == 0 and rc_s == 0 and rc_c == 0),
            "simulated_input_tokens": total_input_tokens,
            "simulated_effective_cost_cny": total_cost,
        }


def run_offline_e2e_ablation() -> dict[str, Any]:
    """Run all 3 arms offline (zero API cost, deterministic real middleware + pytest execution)."""
    t0 = time.perf_counter()
    arm_a = _run_offline_arm("vanilla_qwen_plus", full_stack=False, tiered_models=False)
    arm_b = _run_offline_arm("full_stack_qwen_plus", full_stack=True, tiered_models=False)
    arm_c = _run_offline_arm("full_stack_tiered", full_stack=True, tiered_models=True)
    return {
        "mode": "offline",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "arms": {
            "vanilla_qwen_plus": arm_a,
            "full_stack_qwen_plus": arm_b,
            "full_stack_tiered": arm_c,
        },
    }


def _run_live_arm(
    arm_name: str,
    *,
    app_config: AppConfig,
    lead_model_name: str,
    explorer_model_name: str,
    full_stack: bool,
) -> dict[str, Any]:
    """Run one real DashScope multi-agent audit + repair arm on the 5-module fixture repo."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"repo-audit-live-{arm_name}-") as tmp:
        root = Path(tmp)
        repo_dir = materialize_fixture_repo(root / "repo")
        board = AuditBoardStore(root / "board.sqlite")
        dag_plan = scan_repository_dag(repo_dir, explorer_model_tier=explorer_model_name, fixer_model_tier=lead_model_name)
        thread_id = f"live-{arm_name}"
        counters = {"read_file_backend": 0, "write_backend": 0, "bash_backend": 0}
        tools = _make_workspace_tools(repo_dir, counters)

        cache_store = ToolResultCacheStore()
        blackboard = SubagentFailureBlackboard()
        prompt_store = PromptCacheTelemetryStore()
        b3_mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=full_stack), store=cache_store) if full_stack else None

        explorer_pricing = _pricing_for_model(explorer_model_name)
        lead_pricing = _pricing_for_model(lead_model_name)

        explorer_model = create_chat_model(
            explorer_model_name,
            app_config=app_config,
            attach_tracing=False,
            explicit_cache_breakpoints=False,
            max_retries=6,
        )
        lead_model = create_chat_model(
            lead_model_name,
            app_config=app_config,
            attach_tracing=False,
            explicit_cache_breakpoints=False,
            max_retries=6,
        )

        def _mw(is_fixer: bool):
            mws: list[Any] = []
            if full_stack and is_fixer:
                mws.append(
                    CacheAwareContextMiddleware(
                        CacheAwareOptions(
                            enabled=True,
                            trigger_tokens=3000,
                            preserve_recent_messages=4,
                            min_result_chars=1500,
                            min_calls_between_epochs=2,
                            adaptive_stickiness=True,
                            emit_cache_breakpoints=True,
                        )
                    )
                )
            if full_stack:
                mws.append(SubagentBlackboardMiddleware(blackboard=blackboard))
                assert b3_mw is not None
                mws.append(b3_mw)
            mws.append(ToolErrorHandlingMiddleware())
            mws.append(TokenUsageMiddleware(store=prompt_store))
            mws.append(
                LoopDetectionMiddleware(
                    warn_threshold=3,
                    hard_limit=5,
                    stagnation_detection_enabled=full_stack,
                    jitter_warn_threshold=3,
                    jitter_hard_limit=4,
                    share_stagnation_advisories=full_stack,
                    blackboard=blackboard if full_stack else None,
                )
            )
            return mws

        def _cost_from_messages(msgs: list[Any], pricing: PricingSpec) -> dict[str, Any]:
            ai_msgs = [m for m in msgs if isinstance(m, AIMessage)]
            econ = summarize_prompt_cache_economics(
                ai_msgs,
                input_per_million=pricing.input_per_million,
                input_cache_hit_per_million=pricing.input_cache_hit_per_million,
                output_per_million=pricing.output_per_million,
                currency=pricing.currency,
            )
            return {
                "calls": len(ai_msgs),
                "input_tokens": econ["total_input_tokens"],
                "cache_read_tokens": econ["total_cache_read_tokens"],
                "output_tokens": econ["total_output_tokens"],
                "cost_cny": compute_effective_cost(
                    input_tokens=econ["total_input_tokens"],
                    cache_read_tokens=econ["total_cache_read_tokens"],
                    output_tokens=econ["total_output_tokens"],
                    pricing=pricing,
                ),
            }

        # 1. Parallel read-only Explorer Subagents inspecting billing & shipping (both reading shared core/config.py).
        # Least-privilege capability boundary: Explorers only receive read_file (no bash/write) so parallel static
        # analysis safely shares B3 file cache without triggering fail-closed workspace write barriers.
        read_only_tools = [tools[0]]

        def _run_live_explorer(mod: str, fpath: str, test_path: str, rid: str) -> dict[str, Any]:
            g = create_agent(
                model=explorer_model,
                tools=read_only_tools,
                middleware=_mw(False),
                system_prompt="You are a concise read-only code audit explorer. Read core/config.py, the target module, and its test file, then summarize the exact bug in 2 sentences.",
            )
            out = g.invoke(
                {"messages": [HumanMessage(content=f"Read core/config.py, {fpath}, and {test_path}, and report the exact root cause.")]},
                config={"recursion_limit": 30},
                context={"thread_id": thread_id, "run_id": rid},
            )
            return _cost_from_messages(out["messages"], explorer_pricing)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_exp1 = pool.submit(_run_live_explorer, "billing", "billing/calculator.py", "tests/test_billing.py", "live-exp-billing")
            f_exp2 = pool.submit(_run_live_explorer, "shipping", "shipping/rates.py", "tests/test_shipping.py", "live-exp-shipping")
            exp_usage = [f_exp1.result(), f_exp2.result()]

        # 2. Fixer Subagent fixes both bugs using str_replace and verifies with real pytest.
        fixer_mws = _mw(True)
        fixer_loop = next(m for m in fixer_mws if isinstance(m, LoopDetectionMiddleware))
        fixer_g = create_agent(
            model=lead_model,
            tools=tools,
            middleware=fixer_mws,
            system_prompt=(
                "You are a senior Python fixer. Read core/config.py, billing/calculator.py, and shipping/rates.py; "
                "fix both bugs via str_replace; then run `pytest tests/test_billing.py tests/test_shipping.py tests/test_checkout.py -q` to verify."
            ),
        )
        fixer_out = fixer_g.invoke(
            {"messages": [HumanMessage(content="Fix the duplicate tax bug in billing/calculator.py and threshold bug in shipping/rates.py, then verify with pytest.")]},
            config={"recursion_limit": 60},
            context={"thread_id": thread_id, "run_id": "live-fixer"},
        )
        fixer_usage = _cost_from_messages(fixer_out["messages"], lead_pricing)

        rc_b, pass_b, fail_b, _ = _run_pytest_on_disk(repo_dir, "tests/test_billing.py")
        rc_s, pass_s, fail_s, _ = _run_pytest_on_disk(repo_dir, "tests/test_shipping.py")
        rc_c, pass_c, fail_c, _ = _run_pytest_on_disk(repo_dir, "tests/test_checkout.py")
        if rc_b == 0:
            item_b = board.record_finding(
                user_id="live",
                thread_id=thread_id,
                module_name="billing",
                file_path="billing/calculator.py",
                severity="high",
                root_cause="duplicate tax",
            )
            board.submit_verification(
                user_id="live",
                thread_id=thread_id,
                item_id=item_b["item_id"],
                fix_summary="fixed tax",
                test_command="pytest tests/test_billing.py -q",
                exit_code=0,
                passed_count=pass_b,
                failed_count=fail_b,
                changed_files=["billing/calculator.py"],
            )
        if rc_s == 0 and rc_c == 0:
            item_s = board.record_finding(
                user_id="live",
                thread_id=thread_id,
                module_name="shipping",
                file_path="shipping/rates.py",
                severity="high",
                root_cause="threshold boundary",
            )
            board.submit_verification(
                user_id="live",
                thread_id=thread_id,
                item_id=item_s["item_id"],
                fix_summary="fixed threshold",
                test_command="pytest tests/test_shipping.py tests/test_checkout.py -q",
                exit_code=0,
                passed_count=pass_s + pass_c,
                failed_count=fail_s + fail_c,
                changed_files=["shipping/rates.py"],
            )

        b3_stats = cache_store.get_stats(thread_id)
        total_in = sum(u["input_tokens"] for u in exp_usage) + fixer_usage["input_tokens"]
        total_hit = sum(u["cache_read_tokens"] for u in exp_usage) + fixer_usage["cache_read_tokens"]
        total_out = sum(u["output_tokens"] for u in exp_usage) + fixer_usage["output_tokens"]
        total_cost = round(sum(u["cost_cny"] for u in exp_usage) + fixer_usage["cost_cny"], 6)
        return {
            "arm": arm_name,
            "lead_model": lead_model_name,
            "explorer_model": explorer_model_name,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "dag_shards": dag_plan["source_shard_count"],
            "backend_tool_execs": dict(counters),
            "total_backend_execs": sum(counters.values()),
            "b3_cache_hits": b3_stats.hits,
            "b3_coalesced_hits": b3_stats.coalesced_hits,
            "b3_hit_rate": round(b3_stats.hit_rate, 4),
            "b2_fixer_false_positive": fixer_loop.consume_stop_reason("live-fixer") is not None,
            "tests_passed_on_disk": (rc_b == 0 and rc_s == 0 and rc_c == 0),
            "verified_board_items": board.summary(user_id="live", thread_id=thread_id)["by_status"]["verified"],
            "total_input_tokens": total_in,
            "total_cache_read_tokens": total_hit,
            "total_output_tokens": total_out,
            "effective_cost_cny": total_cost,
        }


def render_e2e_markdown(report: dict[str, Any]) -> str:
    mode = report["mode"]
    lines = [
        f"# Multi-Agent Repo Audit & Repair 3-Arm Ablation (`{mode}`)",
        "",
        "| Arm | Backend Tool Execs | B3 Cache Hits (Coalesced) | Tests Passed | Fixer FP | Cost (CNY) |",
        "| :--- | ---: | ---: | :---: | :---: | ---: |",
    ]
    for arm_name, row in report["arms"].items():
        cost_key = "simulated_effective_cost_cny" if mode == "offline" else "effective_cost_cny"
        lines.append(f"| `{arm_name}` | {row['total_backend_execs']} | {row['b3_cache_hits']} ({row['b3_coalesced_hits']}) | {'PASS' if row['tests_passed_on_disk'] else 'FAIL'} | {row['b2_fixer_false_positive']} | ¥{row[cost_key]:.6f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="3-arm Multi-Agent Repo Audit E2E Ablation")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--lead-model", default="qwen-plus")
    parser.add_argument("--explorer-model", default="qwen-turbo")
    parser.add_argument("--arm-pause-seconds", type=float, default=5.0)
    parser.add_argument("--output-json", default="")
    parser.add_argument("--output-md", default="")
    args = parser.parse_args(argv)

    if args.mode == "offline":
        report = run_offline_e2e_ablation()
    else:
        load_dotenv(_REPO_ROOT / ".env")
        app_config = AppConfig.from_file(str(_REPO_ROOT / "config.yaml"))
        if app_config.get_model_config(args.explorer_model) is None:
            # Synthesize qwen-turbo profile sharing the configured DashScope key/base_url when absent from config.yaml.
            lead_cfg = app_config.get_model_config(args.lead_model)
            assert lead_cfg is not None, f"Model {args.lead_model} not found in config.yaml"
            synth_cfg = lead_cfg.model_copy(update={"name": args.explorer_model, "display_name": args.explorer_model, "model": args.explorer_model})
            app_config = app_config.model_copy(update={"models": [*app_config.models, synth_cfg]})._build_name_indexes()
        t0 = time.perf_counter()
        live_arms: dict[str, Any] = {}
        arm_specs = [
            ("vanilla_qwen_plus", args.lead_model, args.lead_model, False),
            ("full_stack_qwen_plus", args.lead_model, args.lead_model, True),
            ("full_stack_tiered", args.lead_model, args.explorer_model, True),
        ]
        for idx, (arm_name, lead_m, exp_m, fs) in enumerate(arm_specs):
            if idx > 0 and args.arm_pause_seconds > 0:
                time.sleep(args.arm_pause_seconds)
            live_arms[arm_name] = _run_live_arm(
                arm_name,
                app_config=app_config,
                lead_model_name=lead_m,
                explorer_model_name=exp_m,
                full_stack=fs,
            )
        report = {
            "mode": "live",
            "arms": live_arms,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }

    md = render_e2e_markdown(report)
    print(md)
    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.output_md:
        p = Path(args.output_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
