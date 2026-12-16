"""Tests for ToolResultCacheMiddleware (Module B3)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool as as_tool

from deerflow.agents.middlewares.tool_error_handling_middleware import (
    ToolErrorHandlingMiddleware,
    build_lead_runtime_middlewares,
    build_subagent_runtime_middlewares,
)
from deerflow.agents.middlewares.tool_result_cache_middleware import (
    ToolResultCacheMiddleware,
    ToolResultCacheStore,
)
from deerflow.agents.middlewares.tool_result_meta import TOOL_META_KEY
from deerflow.agents.middlewares.tool_transform_meta import read_tool_transforms
from deerflow.config.app_config import AppConfig
from deerflow.config.sandbox_config import SandboxConfig
from deerflow.config.tool_result_cache_config import ToolResultCacheConfig


class _FakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def _req(name: str, args: dict, *, call_id: str = "c1", thread_id: str = "t1"):
    return SimpleNamespace(
        tool_call={"name": name, "args": args, "id": call_id},
        runtime=SimpleNamespace(context={"thread_id": thread_id}),
    )


def test_web_search_and_fetch_normalize_keys_and_respect_ttl():
    clock = {"now": 100.0}
    mw = ToolResultCacheMiddleware(
        ToolResultCacheConfig(enabled=True, web_ttl_seconds=60.0),
        clock=lambda: clock["now"],
    )
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return ToolMessage(content=f"payload-{calls['n']}", tool_call_id=req.tool_call["id"], name=req.tool_call["name"], status="success")

    # Normalized query variants hit same cache entry
    r1 = mw.wrap_tool_call(_req("web_search", {"query": "DeepSeek  Prompt Caching"}, call_id="c1"), handler)
    r2 = mw.wrap_tool_call(_req("web_search", {"query": "  deepseek prompt caching "}, call_id="c2"), handler)
    assert calls["n"] == 1
    assert r1.content == "payload-1"
    assert r2.content == "payload-1"
    assert r2.tool_call_id == "c2"
    transforms = read_tool_transforms(r2)
    assert transforms and transforms[-1]["kind"] == "cached_result"

    # Normalized URL variants (trailing slash, uppercase host, fragment, query order)
    u1 = mw.wrap_tool_call(_req("web_fetch", {"url": "HTTPS://Docs.Example.com/a/?b=2&a=1#sec"}, call_id="u1"), handler)
    u2 = mw.wrap_tool_call(_req("web_fetch", {"url": "https://docs.example.com/a?a=1&b=2"}, call_id="u2"), handler)
    assert calls["n"] == 2
    assert u1.content == u2.content == "payload-2"

    # After TTL expires, must re-execute backend handler
    clock["now"] = 161.0
    r3 = mw.wrap_tool_call(_req("web_search", {"query": "deepseek prompt caching"}, call_id="c3"), handler)
    assert calls["n"] == 3
    assert r3.content == "payload-3"

    stats = mw.get_stats("t1")
    assert stats.hits == 2
    assert stats.misses == 3


def test_cross_subagent_shared_store_and_thread_isolation():
    shared_store = ToolResultCacheStore()
    lead_mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True), store=shared_store)
    subagent_mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True), store=shared_store)

    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return ToolMessage(content=f"res-{calls['n']}", tool_call_id=req.tool_call["id"], name=req.tool_call["name"], status="success")

    lead_mw.wrap_tool_call(_req("web_fetch", {"url": "https://example.com/doc"}, call_id="lead-1", thread_id="shared-thr"), handler)
    sub_hit = subagent_mw.wrap_tool_call(_req("web_fetch", {"url": "https://example.com/doc/"}, call_id="sub-1", thread_id="shared-thr"), handler)
    other_thread = subagent_mw.wrap_tool_call(_req("web_fetch", {"url": "https://example.com/doc"}, call_id="other-1", thread_id="other-thr"), handler)

    assert calls["n"] == 2
    assert sub_hit.content == "res-1"
    assert other_thread.content == "res-2"


def test_precise_file_write_invalidation_preserves_untouched_files():
    mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True))
    file_versions = {"/w/a.py": "a-v1", "/w/b.py": "b-v1"}
    execs = []

    def handler(req):
        name = req.tool_call["name"]
        args = req.tool_call["args"]
        execs.append((name, args.get("path")))
        if name == "read_file":
            return ToolMessage(content=file_versions[args["path"]], tool_call_id=req.tool_call["id"], name=name, status="success")
        if name == "grep":
            return ToolMessage(content=f"grep:{file_versions['/w/a.py']}", tool_call_id=req.tool_call["id"], name=name, status="success")
        if name == "write_file":
            file_versions[args["path"]] = args["content"]
            return ToolMessage(content="OK", tool_call_id=req.tool_call["id"], name=name, status="success")
        raise AssertionError(name)

    assert mw.wrap_tool_call(_req("read_file", {"path": "/w/a.py"}), handler).content == "a-v1"
    assert mw.wrap_tool_call(_req("read_file", {"path": "/w/b.py"}), handler).content == "b-v1"
    assert mw.wrap_tool_call(_req("grep", {"path": "/w", "pattern": "v1"}), handler).content == "grep:a-v1"

    # Mutate only /w/a.py
    mw.wrap_tool_call(_req("write_file", {"path": "/w/a.py", "content": "a-v2"}), handler)

    # /w/a.py and grep MUST re-execute; untouched /w/b.py MUST still hit cache!
    assert mw.wrap_tool_call(_req("read_file", {"path": "/w/a.py"}), handler).content == "a-v2"
    assert mw.wrap_tool_call(_req("grep", {"path": "/w", "pattern": "v1"}), handler).content == "grep:a-v2"
    assert mw.wrap_tool_call(_req("read_file", {"path": "/w/b.py"}), handler).content == "b-v1"

    assert execs.count(("read_file", "/w/a.py")) == 2
    assert execs.count(("grep", "/w")) == 2
    assert execs.count(("read_file", "/w/b.py")) == 1


def test_bash_conservatively_invalidates_all_file_reads():
    mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True))
    content = {"v": "old"}

    def handler(req):
        if req.tool_call["name"] == "read_file":
            return ToolMessage(content=content["v"], tool_call_id=req.tool_call["id"], name="read_file", status="success")
        content["v"] = "new"
        return ToolMessage(content="Exit Code: 0", tool_call_id=req.tool_call["id"], name="bash", status="success")

    assert mw.wrap_tool_call(_req("read_file", {"path": "/w/out.txt"}), handler).content == "old"
    mw.wrap_tool_call(_req("bash", {"command": "echo new > /w/out.txt"}), handler)
    assert mw.wrap_tool_call(_req("read_file", {"path": "/w/out.txt"}), handler).content == "new"


def test_errors_and_metadata_errors_are_never_cached():
    mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True))
    attempt = {"n": 0}

    def handler(req):
        attempt["n"] += 1
        if attempt["n"] == 1:
            return ToolMessage(content="HTTP 503", tool_call_id=req.tool_call["id"], name="web_fetch", status="error")
        if attempt["n"] == 2:
            return ToolMessage(
                content="Partial",
                tool_call_id=req.tool_call["id"],
                name="web_fetch",
                status="success",
                additional_kwargs={TOOL_META_KEY: {"status": "partial_success", "source": "tool_return"}},
            )
        return ToolMessage(content="clean-ok", tool_call_id=req.tool_call["id"], name="web_fetch", status="success")

    r1 = mw.wrap_tool_call(_req("web_fetch", {"url": "https://flaky.test/1"}, call_id="c1"), handler)
    r2 = mw.wrap_tool_call(_req("web_fetch", {"url": "https://flaky.test/1"}, call_id="c2"), handler)
    r3 = mw.wrap_tool_call(_req("web_fetch", {"url": "https://flaky.test/1"}, call_id="c3"), handler)
    r4 = mw.wrap_tool_call(_req("web_fetch", {"url": "https://flaky.test/1"}, call_id="c4"), handler)

    assert [r1.content, r2.content, r3.content, r4.content] == ["HTTP 503", "Partial", "clean-ok", "clean-ok"]
    assert attempt["n"] == 3


@pytest.mark.asyncio
async def test_async_create_agent_integration_with_error_handling():
    execs = {"n": 0}

    @as_tool
    def web_search(query: str) -> str:
        """Async-tested scripted web search."""
        execs["n"] += 1
        return f"hit-{execs['n']}-{query}"

    cache_mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True))
    model = _FakeModel(
        responses=[
            AIMessage(content="", tool_calls=[{"id": "a1", "name": "web_search", "args": {"query": "DeerFlow Cache"}}]),
            AIMessage(content="", tool_calls=[{"id": "a2", "name": "web_search", "args": {"query": "  deerflow   cache "}}]),
            AIMessage(content="Done."),
        ]
    )
    graph = create_agent(model=model, tools=[web_search], middleware=[cache_mw, ToolErrorHandlingMiddleware()])
    result = await graph.ainvoke({"messages": [HumanMessage(content="Search twice.")]}, context={"thread_id": "async-t"})

    assert execs["n"] == 1
    assert cache_mw.get_stats("async-t").hits == 1
    assert result["messages"][-1].content == "Done."


def test_runtime_builders_wire_tool_result_cache_when_enabled():
    cfg_disabled = AppConfig(sandbox=SandboxConfig(use="deerflow.sandbox.local:LocalSandboxProvider"))
    lead_off = build_lead_runtime_middlewares(app_config=cfg_disabled)
    assert not any(isinstance(m, ToolResultCacheMiddleware) for m in lead_off)

    cfg_enabled = AppConfig(
        sandbox=SandboxConfig(use="deerflow.sandbox.local:LocalSandboxProvider"),
        tool_result_cache=ToolResultCacheConfig(enabled=True),
    )
    lead_on = build_lead_runtime_middlewares(app_config=cfg_enabled)
    sub_on = build_subagent_runtime_middlewares(app_config=cfg_enabled)

    lead_cache_idx = next(i for i, m in enumerate(lead_on) if isinstance(m, ToolResultCacheMiddleware))
    lead_err_idx = next(i for i, m in enumerate(lead_on) if isinstance(m, ToolErrorHandlingMiddleware))
    assert lead_cache_idx < lead_err_idx

    sub_cache_idx = next(i for i, m in enumerate(sub_on) if isinstance(m, ToolResultCacheMiddleware))
    sub_err_idx = next(i for i, m in enumerate(sub_on) if isinstance(m, ToolErrorHandlingMiddleware))
    assert sub_cache_idx < sub_err_idx
    # Lead and subagent share the same thread-keyed store by default
    assert lead_on[lead_cache_idx].store is sub_on[sub_cache_idx].store


def test_concurrent_write_in_flight_prevents_stale_cache_hit_and_stale_repopulation():
    """Regression test for parallel tool-batch race: [str_replace, read_file] in one turn."""
    import threading

    mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True))
    file_state = {"content": "v1"}
    write_started = threading.Event()
    allow_write_finish = threading.Event()
    read_results: list[str] = []

    def read_handler(req):
        return ToolMessage(content=file_state["content"], tool_call_id=req.tool_call["id"], name="read_file", status="success")

    def write_handler(req):
        write_started.set()
        assert allow_write_finish.wait(timeout=5.0)
        file_state["content"] = "v2"
        return ToolMessage(content="Updated", tool_call_id=req.tool_call["id"], name="str_replace", status="success")

    # 1. Warm the cache with v1
    assert mw.wrap_tool_call(_req("read_file", {"path": "/w/cfg.py"}, call_id="r1"), read_handler).content == "v1"
    assert mw.wrap_tool_call(_req("read_file", {"path": "/w/cfg.py"}, call_id="r2"), read_handler).content == "v1"
    assert mw.get_stats("t1").hits == 1

    # 2. Launch str_replace in background thread; pause mid-write before disk mutation completes
    writer = threading.Thread(target=lambda: mw.wrap_tool_call(_req("str_replace", {"path": "/w/cfg.py"}, call_id="w1"), write_handler))
    writer.start()
    assert write_started.wait(timeout=5.0)

    # 3. Concurrent read_file MUST bypass cache (no hit increment) AND must NOT repopulate stale v1
    concurrent_msg = mw.wrap_tool_call(_req("read_file", {"path": "/w/cfg.py"}, call_id="r3"), read_handler)
    read_results.append(str(concurrent_msg.content))
    assert mw.get_stats("t1").hits == 1  # bypassed cache, did not serve cached v1

    # 4. Complete write -> v2, then subsequent read_file MUST see fresh v2 (never stale repopulated v1!)
    allow_write_finish.set()
    writer.join(timeout=5.0)
    assert not writer.is_alive()

    post_write = mw.wrap_tool_call(_req("read_file", {"path": "/w/cfg.py"}, call_id="r4"), read_handler)
    assert post_write.content == "v2"
    # And the fresh v2 read IS cached cleanly for subsequent reads
    cached_v2 = mw.wrap_tool_call(_req("read_file", {"path": "/w/cfg.py"}, call_id="r5"), read_handler)
    assert cached_v2.content == "v2"
    assert mw.get_stats("t1").hits == 2


def test_vcr_record_flush_and_replay_zero_backend_executions(tmp_path):
    cassette = tmp_path / "b3_vcr_cassette.json"
    backend_calls = {"n": 0}

    def live_handler(req):
        backend_calls["n"] += 1
        return ToolMessage(
            content=f"live-payload-{req.tool_call['args']}",
            tool_call_id=req.tool_call["id"],
            name=req.tool_call["name"],
            status="success",
        )

    recorder = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True, vcr_mode="record", vcr_cassette_path=str(cassette)))
    recorded = recorder.wrap_tool_call(_req("web_search", {"query": "DeerFlow VCR Cache"}, call_id="rec1"), live_handler)
    assert backend_calls["n"] == 1
    out_path = recorder.flush_vcr()
    assert out_path == cassette and cassette.is_file()

    # Fresh middleware in replay mode serves recorded output with ZERO backend calls (even on a brand-new thread)
    def failing_handler(req):
        raise AssertionError("Replay mode must not execute live backend tool")

    replayer = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True, vcr_mode="replay", vcr_cassette_path=str(cassette)))
    replayed = replayer.wrap_tool_call(_req("web_search", {"query": "  deerflow   vcr cache "}, thread_id="fresh-thread", call_id="rep1"), failing_handler)
    assert replayed.content == recorded.content
    assert replayed.tool_call_id == "rep1"
    transforms = read_tool_transforms(replayed)
    assert any(t.get("kind") == "vcr_replay" and t.get("by") == "ToolResultCacheMiddleware" for t in transforms)


def test_sync_singleflight_coalesces_concurrent_threads_and_isolates_threads():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    shared_store = ToolResultCacheStore()
    mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True), store=shared_store)
    leader_entered = threading.Event()
    release_leader = threading.Event()
    calls: list[str] = []
    calls_lock = threading.Lock()

    def slow_handler(req):
        with calls_lock:
            calls.append(req.tool_call["id"])
        if req.runtime.context["thread_id"] == "thr-shared":
            leader_entered.set()
            assert release_leader.wait(timeout=5.0)
        return ToolMessage(
            content=f"fetched-by-{req.tool_call['id']}",
            tool_call_id=req.tool_call["id"],
            name="web_fetch",
            status="success",
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        f1 = pool.submit(mw.wrap_tool_call, _req("web_fetch", {"url": "https://example.com/spec?b=2&a=1"}, call_id="c1", thread_id="thr-shared"), slow_handler)
        assert leader_entered.wait(timeout=5.0)
        # Waiter on same thread with normalized-equivalent URL joins the in-flight leader
        f2 = pool.submit(mw.wrap_tool_call, _req("web_fetch", {"url": "HTTPS://EXAMPLE.COM/spec/?a=1&b=2#top"}, call_id="c2", thread_id="thr-shared"), slow_handler)
        # Call on a DIFFERENT thread must NOT coalesce with thr-shared
        f_other = pool.submit(mw.wrap_tool_call, _req("web_fetch", {"url": "https://example.com/spec?a=1&b=2"}, call_id="c-other", thread_id="thr-other"), slow_handler)
        other_res = f_other.result(timeout=5.0)
        assert other_res.content == "fetched-by-c-other"

        # Give waiter a moment to register on the flight before releasing leader
        import time

        deadline = time.monotonic() + 2.0
        while not shared_store._sync_flights and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.05)
        release_leader.set()

        r1 = f1.result(timeout=5.0)
        r2 = f2.result(timeout=5.0)

    assert r1.content == "fetched-by-c1"
    assert r2.content == "fetched-by-c1"
    assert r2.tool_call_id == "c2"
    assert calls.count("c1") == 1
    assert "c2" not in calls
    transforms = read_tool_transforms(r2)
    assert any(t.get("kind") == "singleflight_coalesced" and t.get("by") == "ToolResultCacheMiddleware" for t in transforms)
    stats = mw.get_stats("thr-shared")
    assert stats.misses == 1
    assert stats.hits == 1
    assert stats.coalesced_hits == 1


@pytest.mark.asyncio
async def test_async_singleflight_coalesces_concurrent_coroutines_with_unique_call_ids():
    import asyncio

    shared_store = ToolResultCacheStore()
    lead_mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True), store=shared_store)
    sub_mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True), store=shared_store)
    started = asyncio.Event()
    release = asyncio.Event()
    backend_calls = {"n": 0}

    async def slow_async_handler(req):
        backend_calls["n"] += 1
        started.set()
        await release.wait()
        return ToolMessage(
            content=f"async-doc-{backend_calls['n']}",
            tool_call_id=req.tool_call["id"],
            name="read_file",
            status="success",
        )

    t1 = asyncio.create_task(lead_mw.awrap_tool_call(_req("read_file", {"path": "/w/shared.py"}, call_id="a1", thread_id="async-sf"), slow_async_handler))
    await started.wait()
    t2 = asyncio.create_task(sub_mw.awrap_tool_call(_req("read_file", {"path": "/w/./shared.py"}, call_id="a2", thread_id="async-sf"), slow_async_handler))
    t3 = asyncio.create_task(sub_mw.awrap_tool_call(_req("read_file", {"path": "/w/shared.py", "start_line": 1}, call_id="a3", thread_id="async-sf"), slow_async_handler))
    await asyncio.sleep(0.02)
    release.set()

    r1, r2, r3 = await asyncio.gather(t1, t2, t3)
    assert backend_calls["n"] == 1
    assert [r1.content, r2.content, r3.content] == ["async-doc-1", "async-doc-1", "async-doc-1"]
    assert [r1.tool_call_id, r2.tool_call_id, r3.tool_call_id] == ["a1", "a2", "a3"]
    assert any(t.get("kind") == "singleflight_coalesced" for t in read_tool_transforms(r2))
    assert any(t.get("kind") == "singleflight_coalesced" for t in read_tool_transforms(r3))
    stats = lead_mw.get_stats("async-sf")
    assert stats.misses == 1
    assert stats.hits == 2
    assert stats.coalesced_hits == 2


@pytest.mark.asyncio
async def test_singleflight_aborts_sharing_on_concurrent_write_preventing_stale_reads():
    import asyncio

    mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True))
    file_state = {"text": "v1"}
    leader_entered = asyncio.Event()
    release_leader = asyncio.Event()
    read_execs = {"n": 0}

    async def read_handler(req):
        read_execs["n"] += 1
        snap = file_state["text"]
        if req.tool_call["id"] == "r-leader":
            leader_entered.set()
            await release_leader.wait()
        return ToolMessage(content=snap, tool_call_id=req.tool_call["id"], name="read_file", status="success")

    async def write_handler(req):
        file_state["text"] = "v2"
        return ToolMessage(content="OK", tool_call_id=req.tool_call["id"], name="str_replace", status="success")

    # Leader reads v1 and pauses mid-flight; waiter joins the same flight
    t_leader = asyncio.create_task(mw.awrap_tool_call(_req("read_file", {"path": "/w/race.py"}, call_id="r-leader", thread_id="sf-write"), read_handler))
    await leader_entered.wait()
    t_waiter = asyncio.create_task(mw.awrap_tool_call(_req("read_file", {"path": "/w/race.py"}, call_id="r-waiter", thread_id="sf-write"), read_handler))
    await asyncio.sleep(0.02)

    # A concurrent write mutates /w/race.py -> v2 while the leader flight is still running!
    await mw.awrap_tool_call(_req("str_replace", {"path": "/w/race.py"}, call_id="w1", thread_id="sf-write"), write_handler)
    release_leader.set()

    leader_msg, waiter_msg = await asyncio.gather(t_leader, t_waiter)
    assert leader_msg.content == "v1"
    # Waiter MUST reject leader's stale v1 and re-execute to read fresh v2!
    assert waiter_msg.content == "v2"
    assert read_execs["n"] == 2
    assert mw.get_stats("sf-write").coalesced_hits == 0


@pytest.mark.asyncio
async def test_singleflight_does_not_share_errors_or_exceptions_with_waiters():
    import asyncio

    mw = ToolResultCacheMiddleware(ToolResultCacheConfig(enabled=True))
    started = asyncio.Event()
    release = asyncio.Event()
    attempt = {"n": 0}

    async def flaky_handler(req):
        attempt["n"] += 1
        if attempt["n"] == 1:
            started.set()
            await release.wait()
            return ToolMessage(content="HTTP 502", tool_call_id=req.tool_call["id"], name="web_fetch", status="error")
        return ToolMessage(content="clean-v2", tool_call_id=req.tool_call["id"], name="web_fetch", status="success")

    t1 = asyncio.create_task(mw.awrap_tool_call(_req("web_fetch", {"url": "https://flaky.example/x"}, call_id="f1", thread_id="sf-err"), flaky_handler))
    await started.wait()
    t2 = asyncio.create_task(mw.awrap_tool_call(_req("web_fetch", {"url": "https://flaky.example/x"}, call_id="f2", thread_id="sf-err"), flaky_handler))
    await asyncio.sleep(0.02)
    release.set()

    r1, r2 = await asyncio.gather(t1, t2)
    assert r1.status == "error"
    assert r2.status == "success"
    assert r2.content == "clean-v2"
    assert attempt["n"] == 2
    assert mw.get_stats("sf-err").coalesced_hits == 0


class _FakeAtomicRedis:
    """Protocol-accurate in-memory Redis emulator for testing cross-worker Lua scripts."""

    def __init__(self) -> None:
        import threading

        self._lock = threading.Lock()
        self._hashes: dict[str, dict[str, str]] = {}
        self.fail_all = False

    def _check_fail(self) -> None:
        if self.fail_all:
            raise ConnectionError("redis unavailable")

    def hget(self, key: str, field: str) -> str | None:
        self._check_fail()
        with self._lock:
            return self._hashes.get(key, {}).get(field)

    def hincrby(self, key: str, field: str, amount: int = 1) -> int:
        self._check_fail()
        with self._lock:
            h = self._hashes.setdefault(key, {})
            val = int(h.get(field, "0")) + amount
            h[field] = str(val)
            return val

    def delete(self, *keys: str) -> int:
        self._check_fail()
        removed = 0
        with self._lock:
            for k in keys:
                if self._hashes.pop(k, None) is not None:
                    removed += 1
        return removed

    def eval(self, script: str, numkeys: int, *keys_and_args: str):
        import json

        self._check_fail()
        keys = keys_and_args[:numkeys]
        args = keys_and_args[numkeys:]
        from deerflow.agents.middlewares.tool_result_cache_backend import (
            _LUA_BEGIN_FILE_WRITE,
            _LUA_BEGIN_WS_WRITE,
            _LUA_CAPTURE_EPOCHS,
            _LUA_END_FILE_WRITE,
            _LUA_END_WS_WRITE,
            _LUA_GET,
            _LUA_PUT,
        )

        with self._lock:
            if script == _LUA_CAPTURE_EPOCHS:
                meta_k, fe_k = keys
                path = args[0]
                ws = int(self._hashes.get(meta_k, {}).get("workspace_epoch", "0"))
                fe = int(self._hashes.get(fe_k, {}).get(path, "0")) if path else 0
                return [fe, ws]

            if script == _LUA_GET:
                meta_k, fe_k, fi_k, ent_k = keys
                ck, kind, path, now_s = args
                now = float(now_s)
                if kind in {"file", "scan"}:
                    if int(self._hashes.get(meta_k, {}).get("inflight_ws", "0")) > 0:
                        return None
                    if kind == "file" and path and int(self._hashes.get(fi_k, {}).get(path, "0")) > 0:
                        return None
                raw = self._hashes.get(ent_k, {}).get(ck)
                if raw is None:
                    return None
                entry = json.loads(raw)
                if entry.get("ttl_seconds") is not None and (now - float(entry.get("created_at", 0.0))) > float(entry["ttl_seconds"]):
                    self._hashes.get(ent_k, {}).pop(ck, None)
                    return None
                cur_ws = int(self._hashes.get(meta_k, {}).get("workspace_epoch", "0"))
                if kind == "file":
                    cur_fe = int(self._hashes.get(fe_k, {}).get(path, "0"))
                    if int(entry.get("file_epoch", -1)) != cur_fe or int(entry.get("workspace_epoch", -1)) != cur_ws:
                        self._hashes.get(ent_k, {}).pop(ck, None)
                        return None
                elif kind == "scan":
                    if int(entry.get("workspace_epoch", -1)) != cur_ws:
                        self._hashes.get(ent_k, {}).pop(ck, None)
                        return None
                return raw

            if script == _LUA_PUT:
                meta_k, fe_k, fi_k, ent_k = keys
                ck, kind, path, cap_fe_s, cap_ws_s, payload_json, _ttl = args
                cap_fe, cap_ws = int(cap_fe_s), int(cap_ws_s)
                if kind in {"file", "scan"}:
                    if int(self._hashes.get(meta_k, {}).get("inflight_ws", "0")) > 0:
                        return 0
                    if kind == "file" and path and int(self._hashes.get(fi_k, {}).get(path, "0")) > 0:
                        return 0
                cur_ws = int(self._hashes.get(meta_k, {}).get("workspace_epoch", "0"))
                if kind == "file":
                    cur_fe = int(self._hashes.get(fe_k, {}).get(path, "0"))
                    if cur_fe != cap_fe or cur_ws != cap_ws:
                        return 0
                elif kind == "scan":
                    if cur_ws != cap_ws:
                        return 0
                self._hashes.setdefault(ent_k, {})[ck] = payload_json
                return 1

            if script == _LUA_BEGIN_FILE_WRITE:
                meta_k, fe_k, fi_k = keys
                path = args[0]
                if path:
                    h_fi = self._hashes.setdefault(fi_k, {})
                    h_fi[path] = str(int(h_fi.get(path, "0")) + 1)
                    h_fe = self._hashes.setdefault(fe_k, {})
                    h_fe[path] = str(int(h_fe.get(path, "0")) + 1)
                h_m = self._hashes.setdefault(meta_k, {})
                h_m["workspace_epoch"] = str(int(h_m.get("workspace_epoch", "0")) + 1)
                return 1

            if script == _LUA_END_FILE_WRITE:
                meta_k, fe_k, fi_k = keys
                path = args[0]
                if path:
                    h_fi = self._hashes.setdefault(fi_k, {})
                    cur = int(h_fi.get(path, "0"))
                    if cur <= 1:
                        h_fi.pop(path, None)
                    else:
                        h_fi[path] = str(cur - 1)
                    h_fe = self._hashes.setdefault(fe_k, {})
                    h_fe[path] = str(int(h_fe.get(path, "0")) + 1)
                h_m = self._hashes.setdefault(meta_k, {})
                h_m["workspace_epoch"] = str(int(h_m.get("workspace_epoch", "0")) + 1)
                return 1

            if script == _LUA_BEGIN_WS_WRITE:
                (meta_k,) = keys
                h_m = self._hashes.setdefault(meta_k, {})
                h_m["inflight_ws"] = str(int(h_m.get("inflight_ws", "0")) + 1)
                h_m["workspace_epoch"] = str(int(h_m.get("workspace_epoch", "0")) + 1)
                return 1

            if script == _LUA_END_WS_WRITE:
                (meta_k,) = keys
                h_m = self._hashes.setdefault(meta_k, {})
                cur = int(h_m.get("inflight_ws", "0"))
                h_m["inflight_ws"] = str(max(0, cur - 1))
                h_m["workspace_epoch"] = str(int(h_m.get("workspace_epoch", "0")) + 1)
                return 1

        raise AssertionError("Unexpected Lua script")


@pytest.mark.asyncio
async def test_redis_backend_shares_cache_across_workers_and_enforces_write_barrier():
    from deerflow.agents.middlewares.tool_result_cache_backend import RedisToolResultCacheBackend
    from deerflow.agents.middlewares.tool_result_cache_middleware import ToolResultCacheStore

    fake_redis = _FakeAtomicRedis()
    # Two independent worker stores sharing only the Redis backend (simulating batch_task workers).
    backend_a = RedisToolResultCacheBackend(client=fake_redis, key_prefix="test:tc")
    backend_b = RedisToolResultCacheBackend(client=fake_redis, key_prefix="test:tc")
    cfg = ToolResultCacheConfig(enabled=True, backend="redis", redis_url="redis://secret-pass@localhost:6379/0")
    mw_a = ToolResultCacheMiddleware(cfg, store=ToolResultCacheStore(backend=backend_a))
    mw_b = ToolResultCacheMiddleware(cfg, store=ToolResultCacheStore(backend=backend_b))

    # Release policy exposes backend mode but NEVER leaks redis_url credentials.
    import json

    policy = mw_a.release_policy_parameters()
    assert policy["backend"] == "redis"
    assert "redis_url" not in policy
    assert "secret-pass" not in json.dumps(policy)

    file_state = {"content": "v1", "reads": 0}

    async def read_handler(req):
        file_state["reads"] += 1
        return ToolMessage(content=file_state["content"], tool_call_id=req.tool_call["id"], name="read_file", status="success")

    # Worker A misses & populates Redis; Worker B hits across process boundary.
    r1 = await mw_a.awrap_tool_call(_req("read_file", {"path": "/mnt/user-data/workspace/core.py"}, call_id="r1", thread_id="thr-x"), read_handler)
    r2 = await mw_b.awrap_tool_call(_req("read_file", {"path": "/mnt/user-data/workspace/core.py"}, call_id="r2", thread_id="thr-x"), read_handler)
    assert r1.content == "v1"
    assert r2.content == "v1"
    assert file_state["reads"] == 1
    assert mw_b.get_stats("thr-x").hits == 1

    # Worker A starts write barrier -> Worker B bypasses cache & cannot write stale v1 back.
    mw_a.store.begin_file_write("thr-x", "/mnt/user-data/workspace/core.py")
    r_mid = await mw_b.awrap_tool_call(_req("read_file", {"path": "/mnt/user-data/workspace/core.py"}, call_id="r3", thread_id="thr-x"), read_handler)
    assert r_mid.content == "v1"
    assert file_state["reads"] == 2  # forced bypass during remote in-flight write
    file_state["content"] = "v2"
    mw_a.store.end_file_write("thr-x", "/mnt/user-data/workspace/core.py")

    # Worker B reads fresh v2 (stale v1 was rejected by Lua write barrier).
    r4 = await mw_b.awrap_tool_call(_req("read_file", {"path": "/mnt/user-data/workspace/core.py"}, call_id="r4", thread_id="thr-x"), read_handler)
    assert r4.content == "v2"
    assert file_state["reads"] == 3

    # Fail-open: Redis outage must not break tool execution.
    fake_redis.fail_all = True
    r5 = await mw_b.awrap_tool_call(_req("read_file", {"path": "/mnt/user-data/workspace/core.py"}, call_id="r5", thread_id="thr-x"), read_handler)
    assert r5.content == "v2"
    assert file_state["reads"] == 4


def test_sync_wrap_tool_call_shares_redis_cache_and_enforces_write_barrier():
    import time as _time

    from deerflow.agents.middlewares.tool_result_cache_backend import RedisToolResultCacheBackend
    from deerflow.agents.middlewares.tool_result_cache_middleware import ToolResultCacheStore

    fake_redis = _FakeAtomicRedis()
    store_a = ToolResultCacheStore(backend=RedisToolResultCacheBackend(client=fake_redis, key_prefix="test:sync"))
    store_b = ToolResultCacheStore(backend=RedisToolResultCacheBackend(client=fake_redis, key_prefix="test:sync"))
    assert store_a._clock is _time.time

    cfg = ToolResultCacheConfig(enabled=True, backend="redis", redis_url="redis://localhost:6379/0")
    mw_a = ToolResultCacheMiddleware(cfg, store=store_a)
    mw_b = ToolResultCacheMiddleware(cfg, store=store_b)

    state = {"content": "v1", "reads": 0}

    def read_handler(req):
        state["reads"] += 1
        return ToolMessage(content=state["content"], tool_call_id=req.tool_call["id"], name="read_file", status="success")

    r1 = mw_a.wrap_tool_call(_req("read_file", {"path": "/w/a.py"}, call_id="s1", thread_id="thr-sync"), read_handler)
    r2 = mw_b.wrap_tool_call(_req("read_file", {"path": "/w/a.py"}, call_id="s2", thread_id="thr-sync"), read_handler)
    assert r1.content == "v1"
    assert r2.content == "v1"
    assert state["reads"] == 1
    assert mw_b.get_stats("thr-sync").hits == 1

    # Writer on worker A opens write barrier -> worker B bypasses cache & cannot write stale v1 back.
    mw_a.store.begin_file_write("thr-sync", "/w/a.py")
    r_mid = mw_b.wrap_tool_call(_req("read_file", {"path": "/w/a.py"}, call_id="s3", thread_id="thr-sync"), read_handler)
    assert r_mid.content == "v1"
    assert state["reads"] == 2
    state["content"] = "v2"
    mw_a.store.end_file_write("thr-sync", "/w/a.py")

    r3 = mw_b.wrap_tool_call(_req("read_file", {"path": "/w/a.py"}, call_id="s4", thread_id="thr-sync"), read_handler)
    assert r3.content == "v2"
    assert state["reads"] == 3


def test_redis_backend_config_requires_redis_url():
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="redis_url"):
        ToolResultCacheConfig(enabled=True, backend="redis")
