"""Tests for thread-level token usage and context-window usage."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from _router_auth_helpers import make_authed_test_app
from fastapi.testclient import TestClient

from app.gateway import context_usage
from app.gateway.routers import thread_runs


def _aggregate_result() -> dict:
    return {
        "total_tokens": 150,
        "total_input_tokens": 90,
        "total_output_tokens": 60,
        "total_runs": 2,
        "by_model": {"unknown": {"tokens": 150, "runs": 2}},
        "by_caller": {
            "lead_agent": 120,
            "subagent": 25,
            "middleware": 5,
        },
    }


def _make_run_store(*, model_name: str | None = None) -> MagicMock:
    run_store = MagicMock()
    run_store.aggregate_tokens_by_thread = AsyncMock(return_value=_aggregate_result())
    runs = [{"model_name": model_name}] if model_name else []
    run_store.list_by_thread = AsyncMock(return_value=runs)
    return run_store


def _make_app(run_store: MagicMock):
    app = make_authed_test_app()
    app.include_router(thread_runs.router)
    app.state.run_store = run_store
    return app


def test_thread_token_usage_returns_stable_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    run_store = _make_run_store()
    build_context_usage = AsyncMock(return_value=None)
    monkeypatch.setattr(thread_runs, "build_context_usage", build_context_usage)
    app = _make_app(run_store)

    with TestClient(app) as client:
        response = client.get("/api/threads/thread-1/token-usage")

    assert response.status_code == 200
    assert response.json() == {
        "thread_id": "thread-1",
        **_aggregate_result(),
        "total_batch_items": 0,
        "context_usage": None,
    }
    run_store.aggregate_tokens_by_thread.assert_awaited_once_with("thread-1", user_id=None)
    build_context_usage.assert_awaited_once()


def test_thread_token_usage_can_include_active_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    run_store = _make_run_store()
    build_context_usage = AsyncMock(return_value=None)
    monkeypatch.setattr(thread_runs, "build_context_usage", build_context_usage)
    app = _make_app(run_store)

    with TestClient(app) as client:
        response = client.get("/api/threads/thread-1/token-usage?include_active=true")

    assert response.status_code == 200
    run_store.aggregate_tokens_by_thread.assert_awaited_once_with("thread-1", include_active=True, user_id=None)


def test_thread_token_usage_serializes_context_percentage(monkeypatch: pytest.MonkeyPatch) -> None:
    run_store = _make_run_store()
    monkeypatch.setattr(
        thread_runs,
        "build_context_usage",
        AsyncMock(
            return_value={
                "token_count": 350,
                "max_context_tokens": 1000,
                "percentage": 35.0,
            }
        ),
    )
    app = _make_app(run_store)

    with TestClient(app) as client:
        response = client.get("/api/threads/thread-1/token-usage")

    assert response.status_code == 200
    assert response.json()["context_usage"] == {
        "token_count": 350,
        "max_context_tokens": 1000,
        "percentage": 35.0,
    }


def test_build_context_usage_payload_computes_percentage() -> None:
    assert context_usage.build_context_usage_payload(token_count=350, max_context_tokens=1000) == {
        "token_count": 350,
        "max_context_tokens": 1000,
        "percentage": 35.0,
    }


def test_build_context_usage_payload_handles_unknown_capacity() -> None:
    assert context_usage.build_context_usage_payload(token_count=350, max_context_tokens=None) == {
        "token_count": 350,
        "max_context_tokens": None,
        "percentage": None,
    }


@pytest.mark.asyncio
async def test_resolve_thread_model_prefers_latest_run() -> None:
    run_store = _make_run_store(model_name="thread-model")
    app_config = SimpleNamespace(models=[SimpleNamespace(name="fallback-model")])

    assert await context_usage._resolve_thread_model_name(run_store, "thread-1", app_config) == "thread-model"


@pytest.mark.asyncio
async def test_resolve_thread_model_falls_back_to_first_configured_model() -> None:
    run_store = _make_run_store()
    app_config = SimpleNamespace(models=[SimpleNamespace(name="fallback-model")])

    assert await context_usage._resolve_thread_model_name(run_store, "thread-1", app_config) == "fallback-model"


@pytest.mark.asyncio
async def test_build_context_usage_counts_materialized_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    messages = [SimpleNamespace(content="hello")]
    snapshot = SimpleNamespace(values={"messages": messages})
    accessor = SimpleNamespace(aget=AsyncMock(return_value=snapshot))
    monkeypatch.setattr(
        context_usage,
        "build_thread_checkpoint_state_accessor",
        AsyncMock(return_value=(accessor, {"configurable": {"thread_id": "thread-1"}})),
    )
    model_config = SimpleNamespace(context_window=1000)
    app_config = SimpleNamespace(
        models=[SimpleNamespace(name="fallback-model")],
        get_model_config=lambda name: model_config if name == "thread-model" else None,
    )
    monkeypatch.setattr(context_usage, "get_config", lambda: app_config)
    monkeypatch.setattr(context_usage, "_count_messages_approximately", lambda value: 250 if value == messages else 0)

    result = await context_usage.build_context_usage(
        request=SimpleNamespace(app=SimpleNamespace()),
        thread_id="thread-1",
        run_store=_make_run_store(model_name="thread-model"),
    )

    assert result == {
        "token_count": 250,
        "max_context_tokens": 1000,
        "percentage": 25.0,
    }


@pytest.mark.asyncio
async def test_build_context_usage_returns_none_when_checkpoint_read_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        context_usage,
        "build_thread_checkpoint_state_accessor",
        AsyncMock(side_effect=RuntimeError("checkpoint unavailable")),
    )
    monkeypatch.setattr(context_usage, "get_config", lambda: SimpleNamespace())

    result = await context_usage.build_context_usage(
        request=SimpleNamespace(app=SimpleNamespace()),
        thread_id="thread-1",
        run_store=_make_run_store(),
    )

    assert result is None


def test_thread_token_usage_adds_batch_items_as_subagent_work(monkeypatch: pytest.MonkeyPatch) -> None:
    run_store = _make_run_store()
    monkeypatch.setattr(thread_runs, "build_context_usage", AsyncMock(return_value=None))
    app = _make_app(run_store)
    batch_repo = MagicMock()
    batch_repo.list_item_token_usage = AsyncMock(
        return_value=[
            {"item_id": "item-1", "model_name": "model-a", "at": None, "input_tokens": 200, "output_tokens": 60, "total_tokens": 260, "cache_read_tokens": 0},
            # The same item's retry: one item, two attempts.
            {"item_id": "item-1", "model_name": "model-a", "at": None, "input_tokens": 100, "output_tokens": 40, "total_tokens": 140, "cache_read_tokens": 0},
            {"item_id": "item-2", "model_name": None, "at": None, "input_tokens": 8, "output_tokens": 2, "total_tokens": 10, "cache_read_tokens": 0},
        ]
    )
    app.state.subagent_batch_repo = batch_repo

    with TestClient(app) as client:
        response = client.get("/api/threads/thread-1/token-usage")

    assert response.status_code == 200
    data = response.json()
    assert data["total_tokens"] == 150 + 410
    assert data["total_input_tokens"] == 90 + 308
    assert data["total_output_tokens"] == 60 + 102
    assert data["total_runs"] == 2
    assert data["total_batch_items"] == 2
    assert data["by_model"] == {"unknown": {"tokens": 150 + 10, "runs": 2}, "model-a": {"tokens": 400, "runs": 0}}
    assert data["by_caller"] == {"lead_agent": 120, "subagent": 25 + 410, "middleware": 5}
    batch_repo.list_item_token_usage.assert_awaited_once_with(user_id=None, thread_id="thread-1")


def test_thread_token_usage_surfaces_live_cache_telemetry_and_resets_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    from deerflow.agents.middlewares.token_usage_middleware import (
        get_shared_prompt_cache_store,
        reset_shared_prompt_cache_store,
    )
    from deerflow.agents.middlewares.tool_result_cache_middleware import (
        get_shared_tool_result_cache_store,
        reset_shared_tool_result_cache_store,
    )

    tid = "thread-cache-obs-1"
    reset_shared_prompt_cache_store(tid)
    reset_shared_tool_result_cache_store(tid)
    try:
        prompt_store = get_shared_prompt_cache_store()
        prompt_store.record(
            tid,
            {
                "input_tokens": 4000,
                "cache_read_tokens": 3000,
                "cache_hit_rate": 0.75,
                "prefix_preserved": True,
                "cache_bust_suspected": False,
                "suspected_cause": None,
            },
            output_tokens=200,
        )
        tool_store = get_shared_tool_result_cache_store()
        tool_store.put(
            tid,
            "k1",
            content="ok",
            additional_kwargs={},
            ttl_seconds=300.0,
            kind="file",
            target_path="/mnt/user-data/workspace/a.py",
            captured_file_epoch=0,
            captured_workspace_epoch=0,
        )
        assert tool_store.get(tid, "k1", kind="file", target_path="/mnt/user-data/workspace/a.py") is not None

        run_store = _make_run_store()
        monkeypatch.setattr(thread_runs, "build_context_usage", AsyncMock(return_value=None))
        app = _make_app(run_store)

        with TestClient(app) as client:
            response = client.get(f"/api/threads/{tid}/token-usage")

        assert response.status_code == 200
        body = response.json()
        assert body["prompt_cache_economics"]["steps"] == 1
        assert body["prompt_cache_economics"]["total_cache_read_tokens"] == 3000
        assert body["prompt_cache_economics"]["overall_cache_hit_rate"] == 0.75
        assert body["tool_result_cache"]["hits"] == 1
        assert body["tool_result_cache"]["hit_rate"] == 1.0

        # Resetting thread telemetry restores clean baseline shape without leaking state.
        reset_shared_prompt_cache_store(tid)
        reset_shared_tool_result_cache_store(tid)
        with TestClient(app) as client:
            after_reset = client.get(f"/api/threads/{tid}/token-usage")
            forced = client.get(f"/api/threads/{tid}/token-usage?include_cache_telemetry=true")

        assert "prompt_cache_economics" not in after_reset.json()
        assert "tool_result_cache" not in after_reset.json()
        assert forced.json()["prompt_cache_economics"]["steps"] == 0
        assert forced.json()["tool_result_cache"]["hits"] == 0
    finally:
        reset_shared_prompt_cache_store(tid)
        reset_shared_tool_result_cache_store(tid)


@pytest.mark.asyncio
async def test_gateway_thread_delete_evicts_shared_cache_and_telemetry_stores(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.gateway.routers import threads as threads_router
    from deerflow.agents.middlewares.token_usage_middleware import (
        get_shared_prompt_cache_store,
        reset_shared_prompt_cache_store,
    )
    from deerflow.agents.middlewares.tool_result_cache_middleware import (
        get_shared_tool_result_cache_store,
        reset_shared_tool_result_cache_store,
    )

    tid = "thread-delete-evict-1"
    tid_keep = "thread-delete-keep-1"
    reset_shared_prompt_cache_store(tid)
    reset_shared_prompt_cache_store(tid_keep)
    reset_shared_tool_result_cache_store(tid)
    reset_shared_tool_result_cache_store(tid_keep)
    try:
        prompt_store = get_shared_prompt_cache_store()
        for t in (tid, tid_keep):
            prompt_store.record(
                t,
                {"input_tokens": 1000, "cache_read_tokens": 500, "cache_hit_rate": 0.5, "prefix_preserved": True, "cache_bust_suspected": False, "suspected_cause": None},
                output_tokens=50,
            )
        tool_store = get_shared_tool_result_cache_store()
        for t in (tid, tid_keep):
            tool_store.put(
                t,
                "k1",
                content="v",
                additional_kwargs={},
                ttl_seconds=300.0,
                kind="file",
                target_path="/mnt/user-data/workspace/f.py",
                captured_file_epoch=0,
                captured_workspace_epoch=0,
            )

        monkeypatch.setattr(threads_router, "_delete_sandbox_thread_storage", lambda *a, **kw: None)
        monkeypatch.setattr(threads_router, "_delete_thread_data", lambda *a, **kw: threads_router.ThreadDeleteResponse(success=True, message="ok"))
        fake_run_manager = SimpleNamespace(discard_thread_runs=AsyncMock())
        fake_run_store = SimpleNamespace(delete_by_thread=AsyncMock())
        fake_event_store = SimpleNamespace(delete_by_thread=AsyncMock())
        fake_thread_store = SimpleNamespace(delete=AsyncMock())
        monkeypatch.setattr(threads_router, "get_run_manager", lambda _req: fake_run_manager)
        monkeypatch.setattr(threads_router, "get_run_store", lambda _req: fake_run_store)
        monkeypatch.setattr(threads_router, "get_run_event_store", lambda _req: fake_event_store)
        monkeypatch.setattr("app.gateway.deps.get_thread_store", lambda _req: fake_thread_store)
        fake_req = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))

        resp = await threads_router._delete_thread_data_with_reservation(tid, fake_req)
        assert resp.success is True

        # Deleted thread evicted; unrelated thread preserved.
        assert prompt_store.has_thread(tid) is False
        assert prompt_store.has_thread(tid_keep) is True
        assert tool_store.get(tid, "k1", kind="file", target_path="/mnt/user-data/workspace/f.py") is None
        assert tool_store.get(tid_keep, "k1", kind="file", target_path="/mnt/user-data/workspace/f.py") is not None
    finally:
        reset_shared_prompt_cache_store(tid)
        reset_shared_prompt_cache_store(tid_keep)
        reset_shared_tool_result_cache_store(tid)
        reset_shared_tool_result_cache_store(tid_keep)
