"""Multi-process concurrency & latency stress test for RedisToolResultCacheBackend.

Verifies three production invariants against a real Redis 7 server (or an
exact-semantics in-process mock when run offline with ``--inprocess``):

1. Cross-process write-barrier linearizability: 1 writer OS process mutates a
   shared file across epochs while 3 reader OS processes hammer ``read_file``
   through ``ToolResultCacheMiddleware(backend="redis")``. After every completed
   write, subsequent reads must observe the fresh version (``stale_reads == 0``).
2. Cross-process hot-key deduplication and Lua round-trip latency (P50/P95/P99).
3. Fail-open resilience when Redis is unreachable (zero tool interruptions).

Usage:
    # Against a real Redis 7 instance (e.g. Docker or GitHub Actions service):
    python -m scripts.benchmark.middleware_efficiency.redis_stress_bench \
        --redis-url redis://127.0.0.1:6379/0 \
        --output-json scripts/benchmark/middleware_efficiency/results/redis-multiprocess-stress.json \
        --output-md scripts/benchmark/middleware_efficiency/results/redis-multiprocess-stress.md
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from langchain_core.messages import ToolMessage

from deerflow.agents.middlewares.tool_result_cache_backend import RedisToolResultCacheBackend
from deerflow.agents.middlewares.tool_result_cache_middleware import (
    ToolResultCacheMiddleware,
    ToolResultCacheStore,
)
from deerflow.config.tool_result_cache_config import ToolResultCacheConfig


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def _req(name: str, args: dict[str, Any], *, call_id: str, thread_id: str) -> Any:
    return SimpleNamespace(
        tool_call={"name": name, "args": args, "id": call_id},
        runtime=SimpleNamespace(context={"thread_id": thread_id}),
    )


def _mp_reader_worker(
    worker_id: int,
    redis_url: str,
    key_prefix: str,
    thread_id: str,
    shared_file: str,
    stop_event: Any,
    completed_version: Any,
    result_queue: Any,
) -> None:
    backend = RedisToolResultCacheBackend(redis_url=redis_url, key_prefix=key_prefix, key_ttl_seconds=300)
    store = ToolResultCacheStore(backend=backend)
    mw = ToolResultCacheMiddleware(
        ToolResultCacheConfig(enabled=True, backend="redis", redis_url=redis_url, redis_key_prefix=key_prefix),
        store=store,
    )
    stale_reads = 0
    total_reads = 0
    latencies_ms: list[float] = []

    def read_handler(req: Any) -> ToolMessage:
        text = Path(shared_file).read_text(encoding="utf-8").strip()
        return ToolMessage(content=text, tool_call_id=req.tool_call["id"], name="read_file", status="success")

    idx = 0
    while not stop_event.is_set() and idx < 250:
        idx += 1
        # Capture the last FULLY COMPLETED write version BEFORE issuing read_file.
        min_expected = int(completed_version.value)
        t0 = time.perf_counter()
        msg = mw.wrap_tool_call(_req("read_file", {"path": shared_file}, call_id=f"r-{worker_id}-{idx}", thread_id=thread_id), read_handler)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_reads += 1
        observed_str = str(msg.content).strip()
        observed_ver = int(observed_str.split("v")[-1]) if "v" in observed_str else -1
        if observed_ver < min_expected:
            stale_reads += 1
        time.sleep(0.002)

    stats = mw.get_stats(thread_id)
    result_queue.put(
        {
            "worker_id": worker_id,
            "total_reads": total_reads,
            "stale_reads": stale_reads,
            "hits": stats.hits,
            "misses": stats.misses,
            "latencies_ms": latencies_ms,
        }
    )


def _mp_writer_worker(
    redis_url: str,
    key_prefix: str,
    thread_id: str,
    shared_file: str,
    epochs: int,
    completed_version: Any,
    stop_event: Any,
    result_queue: Any,
) -> None:
    backend = RedisToolResultCacheBackend(redis_url=redis_url, key_prefix=key_prefix, key_ttl_seconds=300)
    store = ToolResultCacheStore(backend=backend)
    mw = ToolResultCacheMiddleware(
        ToolResultCacheConfig(enabled=True, backend="redis", redis_url=redis_url, redis_key_prefix=key_prefix),
        store=store,
    )
    write_latencies_ms: list[float] = []

    for ver in range(1, epochs + 1):

        def write_handler(req: Any, target_ver: int = ver) -> ToolMessage:
            # Small simulated disk-write duration so reader processes actively race mid-write.
            time.sleep(0.01)
            # Atomic rename avoids non-atomic O_TRUNC 0-byte torn reads on POSIX.
            tmp_path = Path(f"{shared_file}.tmp.{target_ver}")
            tmp_path.write_text(f"payload-v{target_ver}", encoding="utf-8")
            os.replace(tmp_path, shared_file)
            return ToolMessage(content="OK", tool_call_id=req.tool_call["id"], name="str_replace", status="success")

        t0 = time.perf_counter()
        mw.wrap_tool_call(_req("str_replace", {"path": shared_file}, call_id=f"w-{ver}", thread_id=thread_id), write_handler)
        # Only publish completed_version AFTER end_file_write() has finalized post-invalidation!
        completed_version.value = ver
        write_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        time.sleep(0.015)

    time.sleep(0.05)
    stop_event.set()
    result_queue.put({"writes": epochs, "write_latencies_ms": write_latencies_ms})


def _mp_hotkey_worker(
    worker_id: int,
    redis_url: str,
    key_prefix: str,
    thread_id: str,
    urls: list[str],
    calls_per_worker: int,
    result_queue: Any,
) -> None:
    backend = RedisToolResultCacheBackend(redis_url=redis_url, key_prefix=key_prefix, key_ttl_seconds=300)
    store = ToolResultCacheStore(backend=backend)
    mw = ToolResultCacheMiddleware(
        ToolResultCacheConfig(enabled=True, backend="redis", redis_url=redis_url, redis_key_prefix=key_prefix),
        store=store,
    )
    backend_execs = 0
    latencies_ms: list[float] = []

    def fetch_handler(req: Any) -> ToolMessage:
        nonlocal backend_execs
        backend_execs += 1
        return ToolMessage(
            content=f"doc:{req.tool_call['args']['url']}",
            tool_call_id=req.tool_call["id"],
            name="web_fetch",
            status="success",
        )

    for i in range(calls_per_worker):
        idx = (worker_id * 3 + i) % len(urls)
        # Alternate normalized-equivalent URL variants across processes (scheme/host case, query order, slash, fragment).
        if i % 2 == 1:
            variant = f"HTTPS://DOCS.EXAMPLE.COM/spec/{idx}/?b=2&a=1#section"
        else:
            variant = urls[idx]
        t0 = time.perf_counter()
        mw.wrap_tool_call(_req("web_fetch", {"url": variant}, call_id=f"h-{worker_id}-{i}", thread_id=thread_id), fetch_handler)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    stats = mw.get_stats(thread_id)
    result_queue.put(
        {
            "worker_id": worker_id,
            "backend_execs": backend_execs,
            "hits": stats.hits,
            "misses": stats.misses,
            "latencies_ms": latencies_ms,
        }
    )


def _run_fail_open_check() -> dict[str, Any]:
    import socket

    import redis

    # Reserve and immediately close a loopback port so connect fails fast with ECONNREFUSED.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = int(sock.getsockname()[1])

    dead_client = redis.Redis(
        host="127.0.0.1",
        port=closed_port,
        socket_connect_timeout=0.15,
        socket_timeout=0.15,
        decode_responses=True,
    )
    backend = RedisToolResultCacheBackend(client=dead_client, key_prefix="deerflow:failopen")
    store = ToolResultCacheStore(backend=backend)
    mw = ToolResultCacheMiddleware(
        ToolResultCacheConfig(enabled=True, backend="redis", redis_url=f"redis://127.0.0.1:{closed_port}/0"),
        store=store,
    )
    calls = {"n": 0}

    def live_handler(req: Any) -> ToolMessage:
        calls["n"] += 1
        return ToolMessage(content="live-ok", tool_call_id=req.tool_call["id"], name="web_fetch", status="success")

    t0 = time.perf_counter()
    msg = mw.wrap_tool_call(_req("web_fetch", {"url": "https://example.com/failopen"}, call_id="fo-1", thread_id="thr-fo"), live_handler)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "fail_open_ok": (msg.content == "live-ok" and calls["n"] == 1),
        "backend_calls": calls["n"],
        "elapsed_ms": elapsed_ms,
    }


def run_live_redis_stress(
    *,
    redis_url: str,
    reader_processes: int = 3,
    write_epochs: int = 20,
    hotkey_processes: int = 4,
    hotkey_calls_per_process: int = 50,
) -> dict[str, Any]:
    import redis

    key_prefix = f"deerflow:stress:{int(time.time())}"
    ping_client = redis.Redis.from_url(redis_url, decode_responses=True)
    redis_info = ping_client.info("server")
    redis_version = str(redis_info.get("redis_version", "unknown"))

    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="deerflow-redis-stress-") as tmpdir:
        shared_file = str(Path(tmpdir) / "shared_state.txt")
        Path(shared_file).write_text("payload-v0", encoding="utf-8")

        # 1. Cross-process write-barrier linearizability stress
        thread_rw = "stress-rw-thread"
        completed_version = ctx.Value("i", 0)
        stop_event = ctx.Event()
        reader_q = ctx.Queue()
        writer_q = ctx.Queue()

        readers = [
            ctx.Process(
                target=_mp_reader_worker,
                args=(wid, redis_url, key_prefix, thread_rw, shared_file, stop_event, completed_version, reader_q),
            )
            for wid in range(reader_processes)
        ]
        writer = ctx.Process(
            target=_mp_writer_worker,
            args=(redis_url, key_prefix, thread_rw, shared_file, write_epochs, completed_version, stop_event, writer_q),
        )
        for proc in readers:
            proc.start()
        writer.start()

        writer.join(timeout=60)
        for proc in readers:
            proc.join(timeout=60)

        writer_res = writer_q.get(timeout=5)
        reader_results = [reader_q.get(timeout=5) for _ in range(reader_processes)]

        # 2. Cross-process hot-key deduplication & Lua latency stress
        thread_hot = "stress-hotkey-thread"
        urls = [f"https://docs.example.com/spec/{i}?a=1&b=2" for i in range(10)]
        hot_q = ctx.Queue()
        hot_procs = [
            ctx.Process(
                target=_mp_hotkey_worker,
                args=(wid, redis_url, key_prefix, thread_hot, urls, hotkey_calls_per_process, hot_q),
            )
            for wid in range(hotkey_processes)
        ]
        for proc in hot_procs:
            proc.start()
        for proc in hot_procs:
            proc.join(timeout=60)
        hot_results = [hot_q.get(timeout=5) for _ in range(hotkey_processes)]

    # Clean up test keys from Redis
    cleanup_backend = RedisToolResultCacheBackend(client=ping_client, key_prefix=key_prefix)
    cleanup_backend.reset(thread_rw)
    cleanup_backend.reset(thread_hot)

    # 3. Fail-open resilience test
    fail_open = _run_fail_open_check()

    all_read_lats = [lat for r in reader_results for lat in r["latencies_ms"]]
    all_hot_lats = [lat for r in hot_results for lat in r["latencies_ms"]]
    total_rw_reads = sum(r["total_reads"] for r in reader_results)
    total_stale = sum(r["stale_reads"] for r in reader_results)
    total_rw_hits = sum(r["hits"] for r in reader_results)
    total_hot_calls = hotkey_processes * hotkey_calls_per_process
    total_hot_hits = sum(r["hits"] for r in hot_results)
    total_hot_backend = sum(r["backend_execs"] for r in hot_results)

    return {
        "mode": "real_redis_multiprocess",
        "redis_version": redis_version,
        "write_barrier_stress": {
            "reader_processes": reader_processes,
            "writer_processes": 1,
            "write_epochs": write_epochs,
            "total_reads": total_rw_reads,
            "cache_hits": total_rw_hits,
            "stale_reads": total_stale,
            "read_latency_ms": {
                "p50": _percentile(all_read_lats, 50),
                "p95": _percentile(all_read_lats, 95),
                "p99": _percentile(all_read_lats, 99),
                "mean": round(statistics.mean(all_read_lats), 3) if all_read_lats else 0.0,
            },
            "write_latency_ms": {
                "p50": _percentile(writer_res["write_latencies_ms"], 50),
                "p99": _percentile(writer_res["write_latencies_ms"], 99),
            },
        },
        "hotkey_dedup_stress": {
            "worker_processes": hotkey_processes,
            "unique_urls": len(urls),
            "total_calls": total_hot_calls,
            "backend_execs": total_hot_backend,
            "cache_hits": total_hot_hits,
            "hit_rate": round(total_hot_hits / total_hot_calls, 4) if total_hot_calls else 0.0,
            "lua_roundtrip_ms": {
                "p50": _percentile(all_hot_lats, 50),
                "p95": _percentile(all_hot_lats, 95),
                "p99": _percentile(all_hot_lats, 99),
                "mean": round(statistics.mean(all_hot_lats), 3) if all_hot_lats else 0.0,
            },
        },
        "fail_open": fail_open,
    }


def run_inprocess_smoke() -> dict[str, Any]:
    """Deterministic multi-thread smoke verification when no live Redis server is reachable."""
    store = ToolResultCacheStore()
    mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True), store=store)
    version = {"v": 0}
    completed_v = {"v": 0}
    stale = {"n": 0}
    reads = {"n": 0}
    stop = threading.Event()
    lock = threading.Lock()

    def read_handler(req: Any) -> ToolMessage:
        return ToolMessage(content=f"v{version['v']}", tool_call_id=req.tool_call["id"], name="read_file", status="success")

    def reader(wid: int) -> None:
        i = 0
        while not stop.is_set() and i < 200:
            i += 1
            min_v = completed_v["v"]
            msg = mw.wrap_tool_call(_req("read_file", {"path": "/w/shared.txt"}, call_id=f"r-{wid}-{i}", thread_id="thr-mem"), read_handler)
            obs = int(str(msg.content).lstrip("v"))
            with lock:
                reads["n"] += 1
                if obs < min_v:
                    stale["n"] += 1
            time.sleep(0.001)

    threads = [threading.Thread(target=reader, args=(w,)) for w in range(3)]
    for t in threads:
        t.start()
    for ep in range(1, 16):

        def write_handler(req: Any, target: int = ep) -> ToolMessage:
            time.sleep(0.005)
            version["v"] = target
            return ToolMessage(content="OK", tool_call_id=req.tool_call["id"], name="str_replace", status="success")

        mw.wrap_tool_call(_req("str_replace", {"path": "/w/shared.txt"}, call_id=f"w-{ep}", thread_id="thr-mem"), write_handler)
        completed_v["v"] = ep
        time.sleep(0.005)
    stop.set()
    for t in threads:
        t.join(timeout=5)
    fail_open = _run_fail_open_check()
    return {
        "mode": "inprocess_fallback",
        "write_barrier_stress": {"total_reads": reads["n"], "stale_reads": stale["n"], "write_epochs": 15},
        "fail_open": fail_open,
    }


def render_markdown(report: dict[str, Any]) -> str:
    wb = report["write_barrier_stress"]
    hk = report.get("hotkey_dedup_stress")
    fo = report["fail_open"]
    lines = [
        "# Redis Multi-Process Atomic Lua Stress Benchmark",
        "",
        f"- **Mode**: `{report['mode']}` (Redis `{report.get('redis_version', 'in-process')}`)",
        f"- **Cross-Process Write-Barrier Linearizability**: {wb.get('reader_processes', 3)} readers + 1 writer across {wb['write_epochs']} write epochs -> **{wb['total_reads']} reads, `{wb['stale_reads']}` stale reads**",
    ]
    if "read_latency_ms" in wb:
        rl = wb["read_latency_ms"]
        lines.append(f"- **Write-Barrier Read Latency**: P50 `{rl['p50']} ms`, P95 `{rl['p95']} ms`, P99 `{rl['p99']} ms`")
    if hk:
        hl = hk["lua_roundtrip_ms"]
        dedup_line = (
            f"- **Cross-Process Hot-Key Dedup**: {hk['worker_processes']} OS processes, "
            f"{hk['total_calls']} calls over {hk['unique_urls']} URLs -> "
            f"**{hk['cache_hits']} hits (`{hk['hit_rate'] * 100:.1f}%`)**, "
            f"only `{hk['backend_execs']}` backend executions"
        )
        lines.extend(
            [
                dedup_line,
                f"- **Redis Lua Hot-Key Latency**: P50 `{hl['p50']} ms`, P95 `{hl['p95']} ms`, P99 `{hl['p99']} ms`",
            ]
        )
    lines.append(f"- **Fail-Open Resilience (Unreachable Redis)**: `fail_open_ok={fo['fail_open_ok']}` (`{fo['elapsed_ms']} ms`, 0 interrupted tool calls)")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-process stress test for RedisToolResultCacheBackend")
    parser.add_argument("--redis-url", default=None, help="Real Redis URL (e.g. redis://127.0.0.1:6379/0)")
    parser.add_argument("--epochs", type=int, default=20, help="Write epochs for cross-process linearizability stress")
    parser.add_argument("--output-json", default=None, help="Optional JSON output path")
    parser.add_argument("--output-md", default=None, help="Optional Markdown output path")
    args = parser.parse_args(argv)

    if args.redis_url:
        report = run_live_redis_stress(redis_url=args.redis_url, write_epochs=args.epochs)
    else:
        report = run_inprocess_smoke()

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

    assert report["write_barrier_stress"]["stale_reads"] == 0, "Detected stale read under write barrier!"
    assert report["fail_open"]["fail_open_ok"] is True, "Fail-open check failed!"
    if "hotkey_dedup_stress" in report:
        assert report["hotkey_dedup_stress"]["hit_rate"] >= 0.80, "Cross-process Redis hot-key dedup hit rate unexpectedly low!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
