"""SQLite WAL transactional audit & verified-repair board for multi-agent workflows."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

VALID_SEVERITIES = frozenset({"critical", "high", "medium", "low"})
VALID_STATUSES = frozenset({"pending", "audited", "fixing", "verified", "blocked"})


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


class AuditBoardStore:
    """Owner- and thread-scoped SQLite WAL store for multi-agent audit findings & repairs.

    Enforces two core multi-agent safety invariants:
    1. Atomic claiming: only one fixer subagent can claim a ``pending``/``audited`` item.
    2. Test-gated verification: an item cannot transition to ``verified`` without a
       structured test receipt proving ``exit_code == 0``, ``passed_count >= 1``,
       ``failed_count == 0``, and non-empty ``changed_files``.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_items (
                    item_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    module_name TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    line_number INTEGER,
                    severity TEXT NOT NULL,
                    root_cause TEXT NOT NULL,
                    repro_command TEXT,
                    depends_on_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL,
                    claimed_by TEXT,
                    fix_summary TEXT,
                    verification_json TEXT,
                    blocked_reason TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_items_scope ON audit_items (user_id, thread_id, status)")

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "item_id": row["item_id"],
            "user_id": row["user_id"],
            "thread_id": row["thread_id"],
            "module_name": row["module_name"],
            "file_path": row["file_path"],
            "line_number": row["line_number"],
            "severity": row["severity"],
            "root_cause": row["root_cause"],
            "repro_command": row["repro_command"],
            "depends_on": json.loads(row["depends_on_json"] or "[]"),
            "status": row["status"],
            "claimed_by": row["claimed_by"],
            "fix_summary": row["fix_summary"],
            "verification": json.loads(row["verification_json"]) if row["verification_json"] else None,
            "blocked_reason": row["blocked_reason"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def record_finding(
        self,
        *,
        user_id: str,
        thread_id: str,
        module_name: str,
        file_path: str,
        severity: str,
        root_cause: str,
        line_number: int | None = None,
        repro_command: str | None = None,
        depends_on: list[str] | None = None,
    ) -> dict[str, Any]:
        sev = severity.strip().lower()
        if sev not in VALID_SEVERITIES:
            raise ValueError(f"severity must be one of {sorted(VALID_SEVERITIES)}")
        if not module_name.strip() or not file_path.strip() or not root_cause.strip():
            raise ValueError("module_name, file_path, and root_cause must be non-empty")
        now = _utcnow()
        item_id = f"aud-{uuid.uuid4().hex[:10]}"
        deps = [str(d).strip() for d in (depends_on or []) if str(d).strip()]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_items (
                    item_id, user_id, thread_id, module_name, file_path, line_number,
                    severity, root_cause, repro_command, depends_on_json,
                    status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'audited', ?, ?)
                """,
                (
                    item_id,
                    user_id,
                    thread_id,
                    module_name.strip(),
                    file_path.strip(),
                    line_number,
                    sev,
                    root_cause.strip()[:2000],
                    repro_command.strip()[:500] if repro_command else None,
                    json.dumps(deps),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM audit_items WHERE item_id = ?", (item_id,)).fetchone()
        assert row is not None
        return self._row_to_dict(row)

    def claim_item(
        self,
        *,
        user_id: str,
        thread_id: str,
        item_id: str,
        worker_id: str,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Atomically claim an ``audited``/``pending`` item for fixing.

        Returns ``(True, item)`` if claimed by *worker_id*, or ``(False, current_item)``
        if already claimed/verified/blocked or missing.
        """
        if not worker_id.strip():
            raise ValueError("worker_id must be non-empty")
        now = _utcnow()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                """
                UPDATE audit_items
                SET status = 'fixing', claimed_by = ?, updated_at = ?
                WHERE item_id = ? AND user_id = ? AND thread_id = ? AND status IN ('pending', 'audited')
                """,
                (worker_id.strip(), now, item_id, user_id, thread_id),
            )
            claimed = cur.rowcount == 1
            row = conn.execute(
                "SELECT * FROM audit_items WHERE item_id = ? AND user_id = ? AND thread_id = ?",
                (item_id, user_id, thread_id),
            ).fetchone()
            conn.commit()
        return claimed, (self._row_to_dict(row) if row is not None else None)

    def mark_blocked(
        self,
        *,
        user_id: str,
        thread_id: str,
        item_id: str,
        reason: str,
    ) -> dict[str, Any]:
        if not reason.strip():
            raise ValueError("blocked reason must be non-empty")
        now = _utcnow()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE audit_items
                SET status = 'blocked', blocked_reason = ?, updated_at = ?
                WHERE item_id = ? AND user_id = ? AND thread_id = ? AND status != 'verified'
                """,
                (reason.strip()[:1000], now, item_id, user_id, thread_id),
            )
            if cur.rowcount != 1:
                raise ValueError(f"Item {item_id!r} not found in scope or already verified")
            row = conn.execute("SELECT * FROM audit_items WHERE item_id = ?", (item_id,)).fetchone()
        assert row is not None
        return self._row_to_dict(row)

    def submit_verification(
        self,
        *,
        user_id: str,
        thread_id: str,
        item_id: str,
        fix_summary: str,
        test_command: str,
        exit_code: int,
        passed_count: int,
        failed_count: int,
        changed_files: list[str],
    ) -> dict[str, Any]:
        """Verify and close an audit item ONLY when structured test evidence passes."""
        if not fix_summary.strip() or not test_command.strip():
            raise ValueError("fix_summary and test_command must be non-empty")
        clean_files = [str(f).strip() for f in changed_files if str(f).strip()]
        if not clean_files:
            raise ValueError("changed_files must list at least one modified file")
        if exit_code != 0 or failed_count > 0 or passed_count < 1:
            raise ValueError(f"Verification gate rejected: requires exit_code==0, passed_count>=1, failed_count==0 (got exit_code={exit_code}, passed={passed_count}, failed={failed_count})")

        receipt = {
            "command": test_command.strip(),
            "exit_code": int(exit_code),
            "passed_count": int(passed_count),
            "failed_count": int(failed_count),
            "changed_files": clean_files,
            "verified_at": _utcnow(),
        }
        now = _utcnow()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE audit_items
                SET status = 'verified', fix_summary = ?, verification_json = ?, updated_at = ?
                WHERE item_id = ? AND user_id = ? AND thread_id = ? AND status IN ('audited', 'fixing')
                """,
                (fix_summary.strip()[:2000], json.dumps(receipt), now, item_id, user_id, thread_id),
            )
            if cur.rowcount != 1:
                raise ValueError(f"Item {item_id!r} not found in scope or not eligible for verification")
            row = conn.execute("SELECT * FROM audit_items WHERE item_id = ?", (item_id,)).fetchone()
        assert row is not None
        return self._row_to_dict(row)

    def list_items(
        self,
        *,
        user_id: str,
        thread_id: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM audit_items WHERE user_id = ?"
        params: list[Any] = [user_id]
        if thread_id is not None:
            query += " AND thread_id = ?"
            params.append(thread_id)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at ASC, item_id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def summary(self, *, user_id: str, thread_id: str | None = None) -> dict[str, Any]:
        items = self.list_items(user_id=user_id, thread_id=thread_id)
        counts = {s: 0 for s in sorted(VALID_STATUSES)}
        by_severity = {s: 0 for s in sorted(VALID_SEVERITIES)}
        for item in items:
            counts[item["status"]] = counts.get(item["status"], 0) + 1
            by_severity[item["severity"]] = by_severity.get(item["severity"], 0) + 1
        return {
            "scope": thread_id if thread_id is not None else "all",
            "total_items": len(items),
            "by_status": counts,
            "by_severity": by_severity,
        }

    def render_markdown_report(self, *, user_id: str, thread_id: str | None = None) -> str:
        items = self.list_items(user_id=user_id, thread_id=thread_id)
        stats = self.summary(user_id=user_id, thread_id=thread_id)
        lines = [
            f"# Repository Audit & Repair Report ({stats['scope']})",
            "",
            f"- **Total findings**: {stats['total_items']}",
            f"- **Verified**: {stats['by_status']['verified']} | **Blocked**: {stats['by_status']['blocked']} | **Fixing**: {stats['by_status']['fixing']} | **Audited**: {stats['by_status']['audited']}",
            "",
            "| Item ID | Module | File | Severity | Status | Evidence / Reason |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
        for item in items:
            ver = item.get("verification")
            if isinstance(ver, dict):
                evidence = f"`{ver['command']}` ({ver['passed_count']} passed)"
            elif item.get("blocked_reason"):
                evidence = f"Blocked: {item['blocked_reason']}"
            else:
                evidence = item.get("root_cause", "")[:80]
            loc = f"{item['file_path']}:{item['line_number']}" if item.get("line_number") else item["file_path"]
            lines.append(f"| `{item['item_id']}` | `{item['module_name']}` | `{loc}` | {item['severity']} | **{item['status']}** | {evidence} |")
        return "\n".join(lines)
