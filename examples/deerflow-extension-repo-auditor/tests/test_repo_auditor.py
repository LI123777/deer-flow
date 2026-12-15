"""Isolated package tests for deerflow-extension-repo-auditor (zero deerflow.* host imports)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from deerflow_extension_api import ExtensionPrincipal, ToolContext

from deerflow_extension_repo_auditor import install
from deerflow_extension_repo_auditor.board import AuditBoardStore
from deerflow_extension_repo_auditor.scanner import scan_repository_dag


def _build_fixture_repo(root: Path) -> Path:
    (root / "core").mkdir(parents=True)
    (root / "core" / "config.py").write_text("DEFAULT_RATE = 0.2\n", encoding="utf-8")

    (root / "billing").mkdir()
    (root / "billing" / "calc.py").write_text("from core.config import DEFAULT_RATE\ndef total(x): return x * (1 + DEFAULT_RATE)\n", encoding="utf-8")

    (root / "orders").mkdir()
    (root / "orders" / "service.py").write_text("from core.config import DEFAULT_RATE\nfrom billing.calc import total\ndef checkout(x): return total(x)\n", encoding="utf-8")

    (root / "tests").mkdir()
    (root / "tests" / "test_billing.py").write_text("from billing.calc import total\ndef test_total(): assert total(10) == 12\n", encoding="utf-8")
    (root / "tests" / "test_orders.py").write_text("from orders.service import checkout\ndef test_checkout(): assert checkout(10) == 12\n", encoding="utf-8")
    return root


def test_scanner_builds_topological_dag_identifies_shared_hot_files_and_blocks_traversal(tmp_path: Path) -> None:
    repo = _build_fixture_repo(tmp_path / "repo")
    plan = scan_repository_dag(repo, explorer_model_tier="qwen-turbo", fixer_model_tier="qwen-plus")

    assert plan["source_shard_count"] == 3
    assert plan["test_file_count"] == 2
    # core must precede billing, and billing must precede orders in DAG layers.
    layers = plan["dag_layers"]
    layer_of = {node: idx for idx, layer in enumerate(layers) for node in layer}
    assert layer_of["core"] < layer_of["billing"] < layer_of["orders"]
    assert "core" in plan["shared_hot_shards"]
    assert "core/config.py" in plan["shared_hot_files"]

    by_id = {s["shard_id"]: s for s in plan["shards"]}
    assert by_id["billing"]["pytest_command"] == "pytest tests/test_billing.py -q"
    assert by_id["orders"]["depends_on"] == ["billing", "core"]
    assert by_id["orders"]["recommended_explorer_tier"] == "qwen-turbo"
    assert by_id["orders"]["recommended_fixer_tier"] == "qwen-plus"

    # Rejects path traversal and absolute subpaths.
    with pytest.raises(ValueError, match="relative"):
        scan_repository_dag(repo, subpath=str(tmp_path))
    with pytest.raises(ValueError, match="escapes"):
        scan_repository_dag(repo, subpath="../other")


def test_board_atomic_claiming_verification_gate_and_user_isolation(tmp_path: Path) -> None:
    store = AuditBoardStore(tmp_path / "board.sqlite")
    item = store.record_finding(
        user_id="alice",
        thread_id="thr-1",
        module_name="billing",
        file_path="billing/calc.py",
        line_number=2,
        severity="high",
        root_cause="Off-by-one tax rate",
        repro_command="pytest tests/test_billing.py -q",
    )
    assert item["status"] == "audited"

    # Cross-user isolation: bob cannot claim or list alice's items.
    bob_claimed, bob_item = store.claim_item(user_id="bob", thread_id="thr-1", item_id=item["item_id"], worker_id="fixer-bob")
    assert bob_claimed is False
    assert bob_item is None
    assert store.list_items(user_id="bob", thread_id="thr-1") == []

    # Atomic claim: fixer-1 succeeds, concurrent fixer-2 fails cleanly.
    ok1, claimed1 = store.claim_item(user_id="alice", thread_id="thr-1", item_id=item["item_id"], worker_id="fixer-1")
    ok2, claimed2 = store.claim_item(user_id="alice", thread_id="thr-1", item_id=item["item_id"], worker_id="fixer-2")
    assert ok1 is True and claimed1 is not None and claimed1["claimed_by"] == "fixer-1"
    assert ok2 is False and claimed2 is not None and claimed2["claimed_by"] == "fixer-1"

    # Verification gate rejects failing tests or 0 passed tests.
    with pytest.raises(ValueError, match="Verification gate rejected"):
        store.submit_verification(
            user_id="alice",
            thread_id="thr-1",
            item_id=item["item_id"],
            fix_summary="attempted fix",
            test_command="pytest tests/test_billing.py -q",
            exit_code=1,
            passed_count=0,
            failed_count=1,
            changed_files=["billing/calc.py"],
        )

    verified = store.submit_verification(
        user_id="alice",
        thread_id="thr-1",
        item_id=item["item_id"],
        fix_summary="Fixed multiplier in billing/calc.py",
        test_command="pytest tests/test_billing.py -q",
        exit_code=0,
        passed_count=3,
        failed_count=0,
        changed_files=["billing/calc.py"],
    )
    assert verified["status"] == "verified"
    assert verified["verification"]["passed_count"] == 3

    md = store.render_markdown_report(user_id="alice", thread_id="thr-1")
    assert "billing/calc.py:2" in md
    assert "3 passed" in md


@pytest.mark.asyncio
async def test_install_plugin_end_to_end_and_zero_deerflow_imports(tmp_path: Path) -> None:
    repo = _build_fixture_repo(tmp_path / "repo")
    registered: dict[str, object] = {}

    class _FakeRegistry:
        def plugin(self, contrib):
            registered["plugin"] = contrib
            return True

    install(
        _FakeRegistry(),
        {
            "enabled": True,
            "workspace_root": str(repo),
            "storage_path": str(tmp_path / "audit.sqlite"),
            "explorer_model_tier": "qwen-turbo",
            "fixer_model_tier": "qwen-plus",
        },
    )
    plugin = registered["plugin"]
    assert plugin.namespace == "community.repo-auditor"
    tools = {t.name: t for t in plugin.tools}
    actions = {a.name: a for a in plugin.backend}
    assert set(tools) == {"plan_repo_audit", "record_audit_finding", "claim_audit_item", "submit_fix_verification", "get_audit_board"}
    assert set(actions) == {"status", "report"}

    ctx = ToolContext(principal=ExtensionPrincipal("alice"), settings={}, thread_id="t-1", run_id="r-1")
    plan = json.loads(await tools["plan_repo_audit"].handler({}, ctx))
    assert plan["source_shard_count"] == 3

    finding = json.loads(
        await tools["record_audit_finding"].handler(
            {
                "module_name": "orders",
                "file_path": "orders/service.py",
                "severity": "critical",
                "root_cause": "Missing discount check",
            },
            ctx,
        )
    )
    blocked = json.loads(
        await tools["claim_audit_item"].handler(
            {"item_id": finding["item_id"], "action": "block", "reason": "ModuleNotFoundError: missing_sdk"},
            ctx,
        )
    )
    assert blocked["item"]["status"] == "blocked"

    status = await actions["status"].handler({"thread_id": "t-1"}, SimpleNamespace(principal=ExtensionPrincipal("alice")))
    assert status["board"]["by_status"]["blocked"] == 1
    report = await actions["report"].handler({"thread_id": "t-1"}, SimpleNamespace(principal=ExtensionPrincipal("alice")))
    assert "missing_sdk" in report["markdown"]

    # Extension package must never import deerflow host internals.
    assert not any(mod == "deerflow" or mod.startswith("deerflow.") for mod in sys.modules if mod.startswith("deerflow_extension_repo_auditor"))
