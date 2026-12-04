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
    from deerflow.agents.middlewares.tool_transform_meta import read_tool_transforms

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

    recorder = ToolResultCacheMiddleware(
        ToolResultCacheConfig(enabled=True, vcr_mode="record", vcr_cassette_path=str(cassette))
    )
    recorded = recorder.wrap_tool_call(_req("web_search", {"query": "DeerFlow VCR Cache"}, call_id="rec1"), live_handler)
    assert backend_calls["n"] == 1
    out_path = recorder.flush_vcr()
    assert out_path == cassette and cassette.is_file()

    # Fresh middleware in replay mode serves recorded output with ZERO backend calls (even on a brand-new thread)
    def failing_handler(req):
        raise AssertionError("Replay mode must not execute live backend tool")

    replayer = ToolResultCacheMiddleware(
        ToolResultCacheConfig(enabled=True, vcr_mode="replay", vcr_cassette_path=str(cassette))
    )
    replayed = replayer.wrap_tool_call(_req("web_search", {"query": "  deerflow   vcr cache "}, thread_id="fresh-thread", call_id="rep1"), failing_handler)
    assert replayed.content == recorded.content
    assert replayed.tool_call_id == "rep1"
    transforms = read_tool_transforms(replayed)
    assert any(t.get("kind") == "vcr_replay" and t.get("by") == "ToolResultCacheMiddleware" for t in transforms)
