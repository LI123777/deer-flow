"""Standalone multi-agent repository audit & verified repair extension.

Zero imports from DeerFlow host internals — relies strictly on ``deerflow_extension_api``
and the Python standard library.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

from deerflow_extension_api import (
    BackendAction,
    ModelTool,
    PluginContribution,
    SettingsField,
    extension,
)
from pydantic import BaseModel, ConfigDict, Field

from .board import AuditBoardStore
from .scanner import scan_repository_dag

NAMESPACE = "community.repo-auditor"


class RepoAuditorOptions(BaseModel):
    """Strict, JSON-safe configuration for the repository auditor extension."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True)

    enabled: bool = False
    workspace_root: str = Field(default=".", min_length=1)
    storage_path: str | None = None
    max_scan_files: int = Field(default=200, ge=1, le=1000)
    explorer_model_tier: str = Field(default="qwen-turbo", min_length=1, max_length=80)
    fixer_model_tier: str = Field(default="qwen-plus", min_length=1, max_length=80)


def _resolve_db_path(options: RepoAuditorOptions) -> Path:
    if options.storage_path:
        return Path(options.storage_path)
    return Path(tempfile.gettempdir()) / "deerflow-repo-auditor" / "audit_board.sqlite"


def _scope_from_tool_context(context: Any) -> tuple[str, str]:
    principal = getattr(context, "principal", None)
    user_id = str(getattr(principal, "user_id", None) or "anonymous")
    thread_id = str(getattr(context, "thread_id", None) or "default")
    return user_id, thread_id


def _user_from_action_context(context: Any) -> str:
    principal = getattr(context, "principal", None)
    return str(getattr(principal, "user_id", None) or "anonymous")


@extension(api="0.2.13", name="repo-auditor")
def install(registry, config):
    options = RepoAuditorOptions.model_validate(dict(config))
    store = AuditBoardStore(_resolve_db_path(options))
    workspace_root = Path(options.workspace_root).resolve()

    async def plan_repo_audit_tool(args: dict[str, Any], context: Any) -> str:
        del context
        subpath = args.get("subpath")
        max_files = int(args.get("max_files") or options.max_scan_files)
        plan = await asyncio.to_thread(
            scan_repository_dag,
            workspace_root,
            subpath=str(subpath) if subpath else None,
            max_files=max_files,
            explorer_model_tier=options.explorer_model_tier,
            fixer_model_tier=options.fixer_model_tier,
        )
        return json.dumps(plan, ensure_ascii=False, indent=2)

    async def record_audit_finding_tool(args: dict[str, Any], context: Any) -> str:
        user_id, thread_id = _scope_from_tool_context(context)
        item = await asyncio.to_thread(
            store.record_finding,
            user_id=user_id,
            thread_id=thread_id,
            module_name=str(args["module_name"]),
            file_path=str(args["file_path"]),
            severity=str(args["severity"]),
            root_cause=str(args["root_cause"]),
            line_number=int(args["line_number"]) if args.get("line_number") is not None else None,
            repro_command=str(args["repro_command"]) if args.get("repro_command") else None,
            depends_on=list(args.get("depends_on") or []),
        )
        return json.dumps(item, ensure_ascii=False, indent=2)

    async def claim_audit_item_tool(args: dict[str, Any], context: Any) -> str:
        user_id, thread_id = _scope_from_tool_context(context)
        item_id = str(args["item_id"])
        action = str(args.get("action") or "claim")
        if action == "block":
            updated = await asyncio.to_thread(
                store.mark_blocked,
                user_id=user_id,
                thread_id=thread_id,
                item_id=item_id,
                reason=str(args.get("reason") or "Blocked by external dependency"),
            )
            return json.dumps({"claimed": False, "item": updated}, ensure_ascii=False, indent=2)

        worker_id = str(args.get("worker_id") or getattr(context, "run_id", None) or "fixer")
        claimed, item = await asyncio.to_thread(
            store.claim_item,
            user_id=user_id,
            thread_id=thread_id,
            item_id=item_id,
            worker_id=worker_id,
        )
        return json.dumps({"claimed": claimed, "item": item}, ensure_ascii=False, indent=2)

    async def submit_fix_verification_tool(args: dict[str, Any], context: Any) -> str:
        user_id, thread_id = _scope_from_tool_context(context)
        updated = await asyncio.to_thread(
            store.submit_verification,
            user_id=user_id,
            thread_id=thread_id,
            item_id=str(args["item_id"]),
            fix_summary=str(args["fix_summary"]),
            test_command=str(args["test_command"]),
            exit_code=int(args["exit_code"]),
            passed_count=int(args["passed_count"]),
            failed_count=int(args["failed_count"]),
            changed_files=list(args["changed_files"]),
        )
        return json.dumps(updated, ensure_ascii=False, indent=2)

    async def get_audit_board_tool(args: dict[str, Any], context: Any) -> str:
        user_id, thread_id = _scope_from_tool_context(context)
        status_filter = str(args["status"]) if args.get("status") else None
        items = await asyncio.to_thread(store.list_items, user_id=user_id, thread_id=thread_id, status=status_filter)
        summary = await asyncio.to_thread(store.summary, user_id=user_id, thread_id=thread_id)
        return json.dumps({"summary": summary, "items": items}, ensure_ascii=False, indent=2)

    async def status_action(payload: dict[str, Any], context: Any) -> dict[str, Any]:
        thread_id: str | None = None
        if payload:
            if not isinstance(payload, dict) or set(payload.keys()) - {"thread_id"}:
                raise ValueError("status accepts either no arguments or {'thread_id': str}")
            raw_tid = payload.get("thread_id")
            if raw_tid is not None:
                if not isinstance(raw_tid, str) or not raw_tid.strip():
                    raise ValueError("thread_id must be a non-empty string")
                thread_id = raw_tid.strip()
        user_id = _user_from_action_context(context)
        summary = await asyncio.to_thread(store.summary, user_id=user_id, thread_id=thread_id)
        return {
            "enabled": options.enabled,
            "explorer_model_tier": options.explorer_model_tier,
            "fixer_model_tier": options.fixer_model_tier,
            "board": summary,
        }

    async def report_action(payload: dict[str, Any], context: Any) -> dict[str, Any]:
        thread_id: str | None = None
        if payload:
            if not isinstance(payload, dict) or set(payload.keys()) - {"thread_id"}:
                raise ValueError("report accepts either no arguments or {'thread_id': str}")
            raw_tid = payload.get("thread_id")
            if raw_tid is not None:
                if not isinstance(raw_tid, str) or not raw_tid.strip():
                    raise ValueError("thread_id must be a non-empty string")
                thread_id = raw_tid.strip()
        user_id = _user_from_action_context(context)
        summary = await asyncio.to_thread(store.summary, user_id=user_id, thread_id=thread_id)
        markdown = await asyncio.to_thread(store.render_markdown_report, user_id=user_id, thread_id=thread_id)
        return {"summary": summary, "markdown": markdown}

    tools = (
        ModelTool(
            name="plan_repo_audit",
            description="Statically scan a repository using AST imports to generate dependency-ordered multi-agent module shards, shared hot files, and pytest targets.",
            input_schema={
                "type": "object",
                "properties": {
                    "subpath": {"type": "string", "description": "Optional relative directory under workspace_root to scan."},
                    "max_files": {"type": "integer", "minimum": 1, "maximum": 1000},
                },
                "additionalProperties": False,
            },
            handler=plan_repo_audit_tool,
        ),
        ModelTool(
            name="record_audit_finding",
            description="Record a structured bug or audit finding onto the thread-scoped SQLite audit board.",
            input_schema={
                "type": "object",
                "properties": {
                    "module_name": {"type": "string"},
                    "file_path": {"type": "string"},
                    "line_number": {"type": "integer", "minimum": 1},
                    "severity": {"type": "string", "enum": ["critical", "high", "medium", "low"]},
                    "root_cause": {"type": "string"},
                    "repro_command": {"type": "string"},
                    "depends_on": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["module_name", "file_path", "severity", "root_cause"],
                "additionalProperties": False,
            },
            handler=record_audit_finding_tool,
        ),
        ModelTool(
            name="claim_audit_item",
            description="Atomically claim an audited item for fixing (preventing duplicate concurrent edits) or mark an unresolvable item as blocked.",
            input_schema={
                "type": "object",
                "properties": {
                    "item_id": {"type": "string"},
                    "action": {"type": "string", "enum": ["claim", "block"]},
                    "worker_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["item_id"],
                "additionalProperties": False,
            },
            handler=claim_audit_item_tool,
        ),
        ModelTool(
            name="submit_fix_verification",
            description="Submit real pytest verification evidence to transition a claimed item to verified (rejected if exit_code != 0 or failed_count > 0).",
            input_schema={
                "type": "object",
                "properties": {
                    "item_id": {"type": "string"},
                    "fix_summary": {"type": "string"},
                    "test_command": {"type": "string"},
                    "exit_code": {"type": "integer"},
                    "passed_count": {"type": "integer", "minimum": 0},
                    "failed_count": {"type": "integer", "minimum": 0},
                    "changed_files": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                },
                "required": ["item_id", "fix_summary", "test_command", "exit_code", "passed_count", "failed_count", "changed_files"],
                "additionalProperties": False,
            },
            handler=submit_fix_verification_tool,
        ),
        ModelTool(
            name="get_audit_board",
            description="List all audit findings, claim owners, verification receipts, and status counts for the current thread.",
            input_schema={
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["pending", "audited", "fixing", "verified", "blocked"]},
                },
                "additionalProperties": False,
            },
            handler=get_audit_board_tool,
        ),
    )

    if (
        registry.plugin(
            PluginContribution(
                namespace=NAMESPACE,
                title="多 Agent 代码审计与修复 / Multi-agent repo auditor",
                description="基于 AST 依赖分片 DAG 与 SQLite 事务看板的长程代码审计与测试验收修复插件。",
                enabled=options.enabled,
                fields=(
                    SettingsField("max_scan_files", "最大扫描文件数 / Max scan files", "integer", options.max_scan_files, minimum=1, maximum=1000),
                    SettingsField("explorer_model_tier", "探索子 Agent 模型 / Explorer model tier", "string", options.explorer_model_tier),
                    SettingsField("fixer_model_tier", "修复子 Agent 模型 / Fixer model tier", "string", options.fixer_model_tier),
                ),
                backend=(
                    BackendAction("status", status_action),
                    BackendAction("report", report_action),
                ),
                tools=tools if options.enabled else (),
            )
        )
        is not True
    ):
        raise RuntimeError("repo-auditor requires the full-stack plugin host contract")
