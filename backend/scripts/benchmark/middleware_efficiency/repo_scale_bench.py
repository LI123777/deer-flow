"""Medium/large production repo scalability benchmark for deerflow-extension-repo-auditor.

Validates two real-world scalability concerns interviewers ask about:
1. Running ``scan_repository_dag`` on the REAL DeerFlow 2.0 production harness
   codebase (200+ Python files, real imports, real circular dependencies) to
   measure AST scan latency, topological layering, and shared hot-file detection.
2. Stressing ``AuditBoardStore`` (SQLite WAL + ``BEGIN IMMEDIATE``) with 16
   concurrent threads racing to claim 20 audit findings simultaneously,
   verifying exact 1-winner atomicity and measuring claim P50/P95/P99 latency.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from deerflow_extension_repo_auditor.board import AuditBoardStore
from deerflow_extension_repo_auditor.scanner import scan_repository_dag


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def run_scale_benchmark(repo_root: Path, *, max_files: int = 1000) -> dict[str, Any]:
    target_subpath = "backend/packages/harness/deerflow"
    scan_latencies_ms: list[float] = []
    plan: dict[str, Any] = {}
    for _ in range(3):
        t0 = time.perf_counter()
        plan = scan_repository_dag(repo_root, subpath=target_subpath, max_files=max_files)
        scan_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Concurrent SQLite WAL atomic claim + test-gate benchmark (16 threads x 20 items)
    num_items = 20
    num_workers = 16
    claim_latencies_ms: list[float] = []
    claim_lock = threading.Lock()
    winners_by_item: dict[str, list[str]] = {}
    errors: list[str] = []

    with tempfile.TemporaryDirectory(prefix="deerflow-board-scale-") as tmpdir:
        board = AuditBoardStore(Path(tmpdir) / "scale_board.sqlite")
        item_ids: list[str] = []
        for idx in range(num_items):
            rec = board.record_finding(
                user_id="bench-user",
                thread_id="scale-thread",
                module_name=f"mod_{idx}",
                file_path=f"pkg/mod_{idx}.py",
                severity="high" if idx % 2 == 0 else "medium",
                root_cause=f"Synthetic concurrency finding #{idx}",
                line_number=10 + idx,
            )
            item_ids.append(rec["item_id"])
            winners_by_item[rec["item_id"]] = []

        barrier = threading.Barrier(num_workers)

        def worker(wid: int) -> None:
            barrier.wait(timeout=10.0)
            for iid in item_ids:
                t0 = time.perf_counter()
                try:
                    claimed, _ = board.claim_item(
                        user_id="bench-user",
                        thread_id="scale-thread",
                        item_id=iid,
                        worker_id=f"fixer-{wid}",
                    )
                    dt = (time.perf_counter() - t0) * 1000.0
                    with claim_lock:
                        claim_latencies_ms.append(dt)
                        if claimed:
                            winners_by_item[iid].append(f"fixer-{wid}")
                except Exception as exc:
                    with claim_lock:
                        errors.append(f"{type(exc).__name__}: {exc}")

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futs = [pool.submit(worker, w) for w in range(num_workers)]
            for fut in futs:
                fut.result(timeout=30.0)

        # Verify test gate rejects failing pytest receipts and accepts passing receipts
        gate_rejected_fail = False
        try:
            board.submit_verification(
                user_id="bench-user",
                thread_id="scale-thread",
                item_id=item_ids[0],
                fix_summary="Bad fix",
                test_command="pytest -q",
                exit_code=1,
                passed_count=0,
                failed_count=1,
                changed_files=["pkg/mod_0.py"],
            )
        except ValueError:
            gate_rejected_fail = True

        verified = board.submit_verification(
            user_id="bench-user",
            thread_id="scale-thread",
            item_id=item_ids[0],
            fix_summary="Verified fix",
            test_command="pytest -q",
            exit_code=0,
            passed_count=4,
            failed_count=0,
            changed_files=["pkg/mod_0.py"],
        )

    exact_one_winner = all(len(w) == 1 for w in winners_by_item.values())
    duplicate_claims = sum(max(0, len(w) - 1) for w in winners_by_item.values())
    return {
        "ast_scanner_scale": {
            "target_subpath": target_subpath,
            "total_python_files": plan["total_python_files"],
            "source_shard_count": plan["source_shard_count"],
            "dag_layer_count": len(plan["dag_layers"]),
            "shared_hot_shards": plan["shared_hot_shards"],
            "shared_hot_file_count": len(plan["shared_hot_files"]),
            "scan_latency_ms": {
                "min": round(min(scan_latencies_ms), 2),
                "median": round(statistics.median(scan_latencies_ms), 2),
                "max": round(max(scan_latencies_ms), 2),
            },
        },
        "sqlite_wal_concurrency": {
            "concurrent_threads": num_workers,
            "items": num_items,
            "total_claim_attempts": num_workers * num_items,
            "exact_one_winner_all_items": exact_one_winner,
            "duplicate_claims": duplicate_claims,
            "sqlite_errors": len(errors),
            "gate_rejected_failing_test": gate_rejected_fail,
            "gate_accepted_passing_test": verified["status"] == "verified",
            "claim_latency_ms": {
                "p50": _percentile(claim_latencies_ms, 50),
                "p95": _percentile(claim_latencies_ms, 95),
                "p99": _percentile(claim_latencies_ms, 99),
            },
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    ast_s = report["ast_scanner_scale"]
    wal = report["sqlite_wal_concurrency"]
    return (
        "# Repo-Auditor Real Production Scale & SQLite WAL Concurrency Benchmark\n\n"
        f"- **Target Production Codebase**: `{ast_s['target_subpath']}` (**{ast_s['total_python_files']} Python files**)\n"
        f"- **AST Dependency DAG**: `{ast_s['source_shard_count']}` module shards across `{ast_s['dag_layer_count']}` topological layers, "
        f"`{len(ast_s['shared_hot_shards'])}` shared hot shards (`{ast_s['shared_hot_file_count']}` hot files), "
        f"median scan time **`{ast_s['scan_latency_ms']['median']} ms`**\n"
        f"- **SQLite WAL Atomic Claiming**: `{wal['concurrent_threads']}` threads racing for `{wal['items']}` items "
        f"(`{wal['total_claim_attempts']}` attempts) -> `exact_one_winner={wal['exact_one_winner_all_items']}`, "
        f"`duplicate_claims={wal['duplicate_claims']}`, `sqlite_errors={wal['sqlite_errors']}`\n"
        f"- **Claim Latency**: P50 `{wal['claim_latency_ms']['p50']} ms`, P95 `{wal['claim_latency_ms']['p95']} ms`, P99 `{wal['claim_latency_ms']['p99']} ms`\n"
        f"- **Verification Gate**: rejected `exit_code=1` (`{wal['gate_rejected_failing_test']}`), accepted `exit_code=0` (`{wal['gate_accepted_passing_test']}`)\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scale benchmark for deerflow-extension-repo-auditor")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[4]), help="DeerFlow repo root")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    args = parser.parse_args(argv)

    report = run_scale_benchmark(Path(args.repo_root))
    md = render_markdown(report)
    print(md)
    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.output_md:
        p = Path(args.output_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")

    assert report["sqlite_wal_concurrency"]["exact_one_winner_all_items"] is True
    assert report["sqlite_wal_concurrency"]["sqlite_errors"] == 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
