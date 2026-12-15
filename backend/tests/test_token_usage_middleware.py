"""Tests for TokenUsageMiddleware attribution annotations."""

import logging
from unittest.mock import MagicMock

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph.message import add_messages

from deerflow.agents.middlewares.todo_middleware import TodoMiddleware
from deerflow.agents.middlewares.token_usage_middleware import (
    TOKEN_USAGE_ATTRIBUTION_KEY,
    TokenUsageMiddleware,
    _build_todo_actions,
    _normalize_todos,
)
from deerflow.subagents.status_contract import SUBAGENT_TOKEN_USAGE_KEY


def _make_runtime():
    runtime = MagicMock()
    runtime.context = {"thread_id": "test-thread"}
    return runtime


class TestTokenUsageMiddleware:
    def test_logs_cache_token_details(self, caplog):
        middleware = TokenUsageMiddleware()
        message = AIMessage(
            content="Here is the final answer.",
            usage_metadata={
                "input_tokens": 350,
                "output_tokens": 240,
                "total_tokens": 590,
                "input_token_details": {
                    "audio": 10,
                    "cache_creation": 200,
                    "cache_read": 100,
                },
                "output_token_details": {
                    "audio": 10,
                    "reasoning": 200,
                },
            },
        )

        with caplog.at_level(
            logging.INFO,
            logger="deerflow.agents.middlewares.token_usage_middleware",
        ):
            result = middleware.after_model({"messages": [message]}, _make_runtime())

        assert result is not None
        assert "LLM token usage: input=350 output=240 total=590" in caplog.text
        assert "input_token_details={'audio': 10, 'cache_creation': 200, 'cache_read': 100}" in caplog.text
        assert "output_token_details={'audio': 10, 'reasoning': 200}" in caplog.text

    def test_logs_basic_tokens_when_no_detail_fields_in_usage_metadata(self, caplog):
        """When usage_metadata has only totals (no input_token_details), log just the counts."""
        middleware = TokenUsageMiddleware()
        message = AIMessage(
            content="Here is the final answer.",
            usage_metadata={
                "input_tokens": 350,
                "output_tokens": 240,
                "total_tokens": 590,
            },
        )

        with caplog.at_level(
            logging.INFO,
            logger="deerflow.agents.middlewares.token_usage_middleware",
        ):
            result = middleware.after_model({"messages": [message]}, _make_runtime())

        assert result is not None
        assert "LLM token usage: input=350 output=240 total=590" in caplog.text
        assert "input_token_details" not in caplog.text

    def test_no_log_when_usage_metadata_is_missing(self, caplog):
        """When usage_metadata is absent, no token usage line is logged."""
        middleware = TokenUsageMiddleware()
        message = AIMessage(
            content="Here is the final answer.",
            response_metadata={
                "usage": {
                    "input_tokens": 350,
                    "output_tokens": 240,
                    "total_tokens": 590,
                }
            },
        )

        with caplog.at_level(
            logging.INFO,
            logger="deerflow.agents.middlewares.token_usage_middleware",
        ):
            result = middleware.after_model({"messages": [message]}, _make_runtime())

        assert result is not None
        assert "LLM token usage" not in caplog.text

    def test_annotates_todo_updates_with_structured_actions(self):
        middleware = TokenUsageMiddleware()
        message = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "write_todos:1",
                    "name": "write_todos",
                    "args": {
                        "todos": [
                            {"content": "Inspect streaming path", "status": "completed"},
                            {"content": "Design token attribution schema", "status": "in_progress"},
                        ]
                    },
                }
            ],
            usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        )

        state = {
            "messages": [message],
            "todos": [
                {"content": "Inspect streaming path", "status": "in_progress"},
                {"content": "Design token attribution schema", "status": "pending"},
            ],
        }

        result = middleware.after_model(state, _make_runtime())

        assert result is not None
        updated_message = result["messages"][0]
        attribution = updated_message.additional_kwargs[TOKEN_USAGE_ATTRIBUTION_KEY]
        assert attribution["kind"] == "tool_batch"
        assert attribution["shared_attribution"] is True
        assert attribution["tool_call_ids"] == ["write_todos:1"]
        assert attribution["actions"] == [
            {
                "kind": "todo_complete",
                "content": "Inspect streaming path",
                "tool_call_id": "write_todos:1",
            },
            {
                "kind": "todo_start",
                "content": "Design token attribution schema",
                "tool_call_id": "write_todos:1",
            },
        ]

    def test_stored_todos_with_unreadable_entries_still_get_attribution(self):
        middleware = TokenUsageMiddleware()
        message = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "write_todos:1",
                    "name": "write_todos",
                    "args": {"todos": [{"content": "Ship it", "status": "in_progress"}]},
                }
            ],
            usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        )
        state = {"messages": [message], "todos": ["oops", None, {"content": "Ship it", "status": "pending"}]}

        result = middleware.after_model(state, _make_runtime())

        attribution = result["messages"][0].additional_kwargs[TOKEN_USAGE_ATTRIBUTION_KEY]
        assert attribution["actions"] == [{"kind": "todo_start", "content": "Ship it", "tool_call_id": "write_todos:1"}]

    def test_stored_todos_that_are_not_a_list_still_get_attribution(self):
        middleware = TokenUsageMiddleware()
        message = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "write_todos:1",
                    "name": "write_todos",
                    "args": {"todos": [{"content": "Ship it", "status": "in_progress"}]},
                }
            ],
        )
        state = {"messages": [message], "todos": {"content": "Ship it", "status": "pending"}}

        result = middleware.after_model(state, _make_runtime())

        attribution = result["messages"][0].additional_kwargs[TOKEN_USAGE_ATTRIBUTION_KEY]
        assert attribution["actions"] == [{"kind": "todo_start", "content": "Ship it", "tool_call_id": "write_todos:1"}]

    def test_annotates_subagent_and_search_steps(self):
        middleware = TokenUsageMiddleware()
        message = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "task:1",
                    "name": "task",
                    "args": {
                        "description": "spec-coder patch message grouping",
                        "subagent_type": "general-purpose",
                    },
                },
                {
                    "id": "web_search:1",
                    "name": "web_search",
                    "args": {"query": "LangGraph useStream messages tuple"},
                },
            ],
        )

        result = middleware.after_model({"messages": [message]}, _make_runtime())

        assert result is not None
        attribution = result["messages"][0].additional_kwargs[TOKEN_USAGE_ATTRIBUTION_KEY]
        assert attribution["kind"] == "tool_batch"
        assert attribution["shared_attribution"] is True
        assert attribution["actions"] == [
            {
                "kind": "subagent",
                "description": "spec-coder patch message grouping",
                "subagent_type": "general-purpose",
                "tool_call_id": "task:1",
            },
            {
                "kind": "search",
                "tool_name": "web_search",
                "query": "LangGraph useStream messages tuple",
                "tool_call_id": "web_search:1",
            },
        ]

    def test_marks_final_answer_when_no_tools(self):
        middleware = TokenUsageMiddleware()
        message = AIMessage(content="Here is the final answer.")

        result = middleware.after_model({"messages": [message]}, _make_runtime())

        assert result is not None
        attribution = result["messages"][0].additional_kwargs[TOKEN_USAGE_ATTRIBUTION_KEY]
        assert attribution["kind"] == "final_answer"
        assert attribution["shared_attribution"] is False
        assert attribution["actions"] == []

    def test_annotates_removed_todos(self):
        middleware = TokenUsageMiddleware()
        message = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "write_todos:remove",
                    "name": "write_todos",
                    "args": {
                        "todos": [],
                    },
                }
            ],
        )

        result = middleware.after_model(
            {
                "messages": [message],
                "todos": [
                    {"content": "Archive obsolete plan", "status": "pending"},
                ],
            },
            _make_runtime(),
        )

        assert result is not None
        attribution = result["messages"][0].additional_kwargs[TOKEN_USAGE_ATTRIBUTION_KEY]
        assert attribution["kind"] == "todo_update"
        assert attribution["shared_attribution"] is False
        assert attribution["actions"] == [
            {
                "kind": "todo_remove",
                "content": "Archive obsolete plan",
                "tool_call_id": "write_todos:remove",
            }
        ]

    def test_merges_subagent_usage_by_message_position_when_ai_message_ids_are_missing(self):
        middleware = TokenUsageMiddleware()
        first_dispatch = AIMessage(
            content="",
            tool_calls=[{"id": "task:first", "name": "task", "args": {}}],
        )
        second_dispatch = AIMessage(
            content="",
            tool_calls=[
                {"id": "task:second-a", "name": "task", "args": {}},
                {"id": "task:second-b", "name": "task", "args": {}},
            ],
        )
        messages = [
            first_dispatch,
            ToolMessage(content="first", tool_call_id="task:first"),
            second_dispatch,
            ToolMessage(
                content="second-a",
                tool_call_id="task:second-a",
                additional_kwargs={SUBAGENT_TOKEN_USAGE_KEY: {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}},
            ),
            ToolMessage(
                content="second-b",
                tool_call_id="task:second-b",
                additional_kwargs={SUBAGENT_TOKEN_USAGE_KEY: {"input_tokens": 20, "output_tokens": 7, "total_tokens": 27}},
            ),
            AIMessage(content="done"),
        ]

        result = middleware.after_model({"messages": messages}, _make_runtime())

        assert result is not None
        usage_updates = [message for message in result["messages"] if getattr(message, "usage_metadata", None)]
        assert len(usage_updates) == 1
        updated = usage_updates[0]
        assert updated.tool_calls == second_dispatch.tool_calls
        assert updated.usage_metadata == {
            "input_tokens": 30,
            "output_tokens": 12,
            "total_tokens": 42,
        }

    def test_reused_tool_call_id_keeps_usage_scoped_to_each_run_history(self):
        middleware = TokenUsageMiddleware()
        tool_call_id = "reused-provider-tool-call-id"

        def apply_usage(usage):
            dispatch = AIMessage(
                content="",
                tool_calls=[{"id": tool_call_id, "name": "task", "args": {}}],
            )
            messages = [
                dispatch,
                ToolMessage(
                    content="task result",
                    tool_call_id=tool_call_id,
                    additional_kwargs={SUBAGENT_TOKEN_USAGE_KEY: usage},
                ),
                AIMessage(content="done"),
            ]

            result = middleware.after_model({"messages": messages}, _make_runtime())

            assert result is not None
            return next(message.usage_metadata for message in result["messages"] if getattr(message, "usage_metadata", None))

        assert apply_usage({"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}) == {
            "input_tokens": 10,
            "output_tokens": 2,
            "total_tokens": 12,
        }
        assert apply_usage({"input_tokens": 90, "output_tokens": 8, "total_tokens": 98}) == {
            "input_tokens": 90,
            "output_tokens": 8,
            "total_tokens": 98,
        }

    def test_subagent_usage_attribution_is_idempotent_when_state_is_reprocessed(self):
        middleware = TokenUsageMiddleware()
        dispatch = AIMessage(
            id="dispatch-message",
            content="",
            tool_calls=[{"id": "task:replayed", "name": "task", "args": {}}],
        )
        tool_result = ToolMessage(
            id="tool-message",
            content="task result",
            tool_call_id="task:replayed",
            additional_kwargs={
                SUBAGENT_TOKEN_USAGE_KEY: {
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "total_tokens": 12,
                }
            },
        )
        final = AIMessage(id="final-message", content="done")
        messages = [dispatch, tool_result, final]

        first_update = middleware.after_model({"messages": messages}, _make_runtime())

        assert first_update is not None
        checkpoint_messages = add_messages(messages, first_update["messages"])
        updated_dispatch = next(message for message in checkpoint_messages if message.id == dispatch.id)
        assert updated_dispatch.usage_metadata == {
            "input_tokens": 10,
            "output_tokens": 2,
            "total_tokens": 12,
        }

        second_update = middleware.after_model({"messages": checkpoint_messages}, _make_runtime())

        assert second_update is None


class TestBuildTodoActions:
    def test_duplicate_content_emits_todo_remove(self):
        """When next_todos has duplicate content entries that exhaust previous_by_content,
        the positional fallback must not consume an unrelated previous todo as matched.
        The unrelated previous entry should still produce a todo_remove action."""
        previous = [
            {"content": "A", "status": "pending"},
            {"content": "B", "status": "pending"},
        ]
        next_todos = [
            {"content": "A", "status": "in_progress"},
            {"content": "A", "status": "completed"},
        ]
        actions = _build_todo_actions(previous, next_todos)
        assert any(a.get("kind") == "todo_remove" and a.get("content") == "B" for a in actions), f"Expected todo_remove for B but got: {actions}"


@pytest.mark.parametrize(
    "status, expected_status",
    [
        ("pending", "pending"),
        ("in_progress", "in_progress"),
        ("completed", "completed"),
        ("blocked", "blocked"),
        ("waiting", "waiting"),
        ("unknown", None),
        (None, None),
        (True, None),
        (1, None),
        ([], None),
        ({}, None),
    ],
)
def test_normalize_todos_only_keeps_valid_string_statuses(status, expected_status):
    todo = {"content": "Example task", "status": status}
    expected = {"content": "Example task"}
    if expected_status is not None:
        expected["status"] = expected_status

    assert _normalize_todos([todo]) == [expected]


class _ToolCallingModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("status", [[], {}, "unknown", "completed", "blocked", "waiting"], ids=["list", "dict", "unknown-string", "completed", "blocked", "waiting"])
async def test_todo_validation_remains_recoverable_with_token_attribution(status, use_async):
    """Attribution runs before ToolNode validates model-generated TODO arguments."""
    todo = {"content": "Example task", "status": status}
    model = _ToolCallingModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "write_todos", "id": "todo-call", "args": {"todos": [todo]}}]),
            AIMessage(content="Final answer"),
        ]
    )
    graph = create_agent(model=model, tools=[], middleware=[TodoMiddleware(), TokenUsageMiddleware()])
    state = {"messages": [HumanMessage(content="Plan the example task")]}

    result = await graph.ainvoke(state) if use_async else graph.invoke(state)

    assert result["messages"][-1].content == "Final answer"
    tool_messages = [message for message in result["messages"] if isinstance(message, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].tool_call_id == "todo-call"
    if isinstance(status, str) and status in {"completed", "blocked", "waiting"}:
        assert tool_messages[0].status == "success"
        assert result["todos"] == [todo]
    else:
        assert tool_messages[0].status == "error"
        assert "todos.0.status" in tool_messages[0].content
        assert not result.get("todos")
    dispatch = next(message for message in result["messages"] if isinstance(message, AIMessage) and message.tool_calls)
    assert dispatch.tool_calls[0]["args"] == {"todos": [todo]}
    assert dispatch.additional_kwargs[TOKEN_USAGE_ATTRIBUTION_KEY]["tool_call_ids"] == ["todo-call"]


class TestPromptCacheEconomicsAndBustAttribution:
    """Module B1 telemetry: prompt-cache hit rate, suspected cache-bust detection, and effective cost."""

    def test_stamps_prompt_cache_metrics_and_flags_cache_bust(self, caplog):
        from deerflow.agents.middlewares.token_usage_middleware import (
            PROMPT_CACHE_METRICS_KEY,
            summarize_prompt_cache_economics,
        )

        mw = TokenUsageMiddleware()
        turn1 = AIMessage(
            content="step 1",
            usage_metadata={"input_tokens": 3000, "output_tokens": 50, "total_tokens": 3050, "input_token_details": {"cache_read": 0}},
        )
        turn2 = AIMessage(
            content="step 2",
            usage_metadata={"input_tokens": 5500, "output_tokens": 60, "total_tokens": 5560, "input_token_details": {"cache_read": 5000}},
        )
        turn3_busted = AIMessage(
            content="step 3",
            usage_metadata={"input_tokens": 3200, "output_tokens": 40, "total_tokens": 3240, "input_token_details": {"cache_read": 0}},
        )

        r1 = mw.after_model({"messages": [turn1]}, _make_runtime())
        m1 = r1["messages"][0]
        assert m1.additional_kwargs[PROMPT_CACHE_METRICS_KEY]["cache_hit_rate"] == 0.0
        assert m1.additional_kwargs[PROMPT_CACHE_METRICS_KEY]["cache_bust_suspected"] is False

        r2 = mw.after_model({"messages": [m1, turn2]}, _make_runtime())
        m2 = r2["messages"][0]
        assert m2.additional_kwargs[PROMPT_CACHE_METRICS_KEY]["cache_hit_rate"] == pytest.approx(5000 / 5500, abs=1e-4)
        assert m2.additional_kwargs[PROMPT_CACHE_METRICS_KEY]["cache_bust_suspected"] is False

        with caplog.at_level("WARNING"):
            r3 = mw.after_model({"messages": [m1, m2, turn3_busted]}, _make_runtime())
        m3 = r3["messages"][0]
        assert m3.additional_kwargs[PROMPT_CACHE_METRICS_KEY]["cache_bust_suspected"] is True
        assert "Prompt cache bust suspected" in caplog.text

        summary = summarize_prompt_cache_economics(
            [m1, m2, m3],
            input_per_million=0.8,
            input_cache_hit_per_million=0.16,
            output_per_million=2.0,
            currency="CNY",
        )
        assert summary["steps"] == 3
        assert summary["total_input_tokens"] == 11700
        assert summary["total_cache_read_tokens"] == 5000
        assert summary["cache_bust_count"] == 1
        assert summary["cache_bust_steps"] == [3]
        assert summary["effective_cost"] < summary["uncached_baseline_cost"]

    def test_prefix_diff_attributes_tool_transform_vs_system_mutation_vs_provider_replica_miss(self):
        from types import SimpleNamespace

        from langchain_core.messages import SystemMessage

        from deerflow.agents.middlewares.token_usage_middleware import (
            PROMPT_CACHE_METRICS_KEY,
            summarize_prompt_cache_economics,
        )
        from deerflow.agents.middlewares.tool_transform_meta import append_tool_transform

        mw = TokenUsageMiddleware()
        runtime = _make_runtime()
        sys1 = SystemMessage(content="System v1 " * 200)
        u1 = HumanMessage(content="Audit repo")
        a1 = AIMessage(content="", tool_calls=[{"id": "c1", "name": "read_file", "args": {"path": "a.py"}}])
        t1_raw = ToolMessage(content="X" * 4000, tool_call_id="c1", name="read_file")

        def _req(sys_msg, msgs):
            return SimpleNamespace(system_message=sys_msg, messages=msgs, runtime=runtime)

        # Turn 1: cold start
        mw.wrap_model_call(_req(sys1, [u1]), lambda r: r)
        r1 = mw.after_model(
            {"messages": [u1, AIMessage(content="ok1", usage_metadata={"input_tokens": 2000, "output_tokens": 20, "total_tokens": 2020, "input_token_details": {"cache_read": 0}})]},
            runtime,
        )
        m1 = r1["messages"][0]
        assert m1.additional_kwargs[PROMPT_CACHE_METRICS_KEY]["prefix_preserved"] is None

        # Turn 2: append-only (prefix preserved) -> high cache hit
        mw.wrap_model_call(_req(sys1, [u1, a1, t1_raw]), lambda r: r)
        r2 = mw.after_model(
            {"messages": [m1, a1, t1_raw, AIMessage(content="ok2", usage_metadata={"input_tokens": 3500, "output_tokens": 20, "total_tokens": 3520, "input_token_details": {"cache_read": 3200}})]},
            runtime,
        )
        m2 = r2["messages"][0]
        assert m2.additional_kwargs[PROMPT_CACHE_METRICS_KEY]["prefix_preserved"] is True
        assert m2.additional_kwargs[PROMPT_CACHE_METRICS_KEY]["suspected_cause"] is None

        # Turn 3: append-only prefix 100% preserved, yet provider drops cache_read -> provider_replica_miss!
        u2 = HumanMessage(content="Next check")
        mw.wrap_model_call(_req(sys1, [u1, a1, t1_raw, u2]), lambda r: r)
        r3 = mw.after_model(
            {"messages": [m1, m2, u2, AIMessage(content="ok3", usage_metadata={"input_tokens": 3600, "output_tokens": 20, "total_tokens": 3620, "input_token_details": {"cache_read": 0}})]},
            runtime,
        )
        m3 = r3["messages"][0]
        assert m3.additional_kwargs[PROMPT_CACHE_METRICS_KEY]["cache_bust_suspected"] is True
        assert m3.additional_kwargs[PROMPT_CACHE_METRICS_KEY]["prefix_preserved"] is True
        assert m3.additional_kwargs[PROMPT_CACHE_METRICS_KEY]["suspected_cause"] == "provider_replica_miss"

        # Turn 4: warm hit again, then Turn 5: middleware compacts t1_raw with append_tool_transform!
        u3 = HumanMessage(content="More")
        mw.wrap_model_call(_req(sys1, [u1, a1, t1_raw, u2, u3]), lambda r: r)
        r4 = mw.after_model(
            {"messages": [m1, m2, m3, u3, AIMessage(content="ok4", usage_metadata={"input_tokens": 3700, "output_tokens": 20, "total_tokens": 3720, "input_token_details": {"cache_read": 3500}})]},
            runtime,
        )
        m4 = r4["messages"][0]

        compacted_kwargs: dict = {}
        append_tool_transform(compacted_kwargs, "cache_aware_epoch_compacted", by="CacheAwareContextMiddleware", source_sha256="a" * 64)
        t1_compacted = t1_raw.model_copy(update={"content": "shortened", "additional_kwargs": compacted_kwargs})
        mw.wrap_model_call(_req(sys1, [u1, a1, t1_compacted, u2, u3]), lambda r: r)
        r5 = mw.after_model(
            {"messages": [m1, m2, m3, m4, AIMessage(content="ok5", usage_metadata={"input_tokens": 2200, "output_tokens": 20, "total_tokens": 2220, "input_token_details": {"cache_read": 500}})]},
            runtime,
        )
        m5 = r5["messages"][0]
        metrics5 = m5.additional_kwargs[PROMPT_CACHE_METRICS_KEY]
        assert metrics5["cache_bust_suspected"] is True
        assert metrics5["prefix_preserved"] is False
        assert metrics5["first_diverged_index"] == 3  # [0]=sys1, [1]=u1, [2]=a1, [3]=t1
        assert metrics5["suspected_cause"] == "tool_transform:CacheAwareContextMiddleware:cache_aware_epoch_compacted"

        # Turn 6: SystemMessage mutated at index 0 -> system_message_mutated!
        sys2 = SystemMessage(content="System v2 mutated " * 200)
        mw.wrap_model_call(_req(sys2, [u1, a1, t1_compacted, u2, u3]), lambda r: r)
        r6 = mw.after_model(
            {"messages": [m1, m2, m3, m4, m5, AIMessage(content="ok6", usage_metadata={"input_tokens": 2250, "output_tokens": 20, "total_tokens": 2270, "input_token_details": {"cache_read": 0}})]},
            runtime,
        )
        m6 = r6["messages"][0]
        assert m6.additional_kwargs[PROMPT_CACHE_METRICS_KEY]["first_diverged_index"] == 0
        assert m6.additional_kwargs[PROMPT_CACHE_METRICS_KEY]["suspected_cause"] == "system_message_mutated"

        summary = summarize_prompt_cache_economics([m1, m2, m3, m4, m5, m6])
        assert summary["cache_bust_count"] == 2
        assert summary["bust_causes"] == {
            "provider_replica_miss": 1,
            "tool_transform:CacheAwareContextMiddleware:cache_aware_epoch_compacted": 1,
        }

    def test_live_prompt_cache_summary_tracks_threads_pricing_idempotency_and_reset(self):
        from types import SimpleNamespace

        from langchain_core.messages import SystemMessage

        mw = TokenUsageMiddleware()
        rt_a = SimpleNamespace(context={"thread_id": "thr-a", "run_id": "r1"})
        rt_b = SimpleNamespace(context={"thread_id": "thr-b", "run_id": "r1"})
        sys_msg = SystemMessage(content="System " * 100)
        u1 = HumanMessage(content="Hello")

        # Thread A: turn 1 cold, turn 2 warm hit, turn 3 replica miss bust
        mw.wrap_model_call(SimpleNamespace(system_message=sys_msg, messages=[u1], runtime=rt_a), lambda r: r)
        m1 = mw.after_model(
            {"messages": [u1, AIMessage(content="a1", usage_metadata={"input_tokens": 2000, "output_tokens": 50, "total_tokens": 2050, "input_token_details": {"cache_read": 0}})]},
            rt_a,
        )["messages"][0]

        mw.wrap_model_call(SimpleNamespace(system_message=sys_msg, messages=[u1, m1], runtime=rt_a), lambda r: r)
        m2 = mw.after_model(
            {"messages": [u1, m1, AIMessage(content="a2", usage_metadata={"input_tokens": 3000, "output_tokens": 100, "total_tokens": 3100, "input_token_details": {"cache_read": 2400}})]},
            rt_a,
        )["messages"][0]

        # Re-applying on already-annotated m2 MUST be idempotent (no double counting!)
        assert mw.after_model({"messages": [u1, m1, m2]}, rt_a) is None

        u2 = HumanMessage(content="More")
        mw.wrap_model_call(SimpleNamespace(system_message=sys_msg, messages=[u1, m1, u2], runtime=rt_a), lambda r: r)
        mw.after_model(
            {"messages": [u1, m1, m2, u2, AIMessage(content="a3", usage_metadata={"input_tokens": 3500, "output_tokens": 50, "total_tokens": 3550, "input_token_details": {"cache_read": 0}})]},
            rt_a,
        )

        # Thread B: 1 warm turn
        mw.wrap_model_call(SimpleNamespace(system_message=sys_msg, messages=[u1], runtime=rt_b), lambda r: r)
        mw.after_model(
            {"messages": [u1, AIMessage(content="b1", usage_metadata={"input_tokens": 4000, "output_tokens": 200, "total_tokens": 4200, "input_token_details": {"cache_read": 3200}})]},
            rt_b,
        )

        sum_a = mw.get_prompt_cache_summary(
            "thr-a",
            input_per_million=0.8,
            input_cache_hit_per_million=0.16,
            output_per_million=2.0,
            currency="CNY",
        )
        assert sum_a["scope"] == "thr-a"
        assert sum_a["steps"] == 3
        assert sum_a["total_input_tokens"] == 8500
        assert sum_a["total_cache_read_tokens"] == 2400
        assert sum_a["total_output_tokens"] == 200
        assert sum_a["cache_bust_count"] == 1
        assert sum_a["bust_causes"] == {"provider_replica_miss": 1}
        assert sum_a["last_suspected_cause"] == "provider_replica_miss"
        assert sum_a["cache_savings"] > 0.0
        assert sum_a["effective_cost"] < sum_a["uncached_baseline_cost"]

        sum_all = mw.get_prompt_cache_summary()
        assert sum_all["scope"] == "all"
        assert sum_all["tracked_threads"] == 2
        assert sum_all["steps"] == 4
        assert sum_all["total_input_tokens"] == 12500
        assert sum_all["total_cache_read_tokens"] == 5600

        # Resetting thread A clears only thread A
        mw.reset("thr-a")
        assert mw.get_prompt_cache_summary("thr-a")["steps"] == 0
        assert mw.get_prompt_cache_summary("thr-b")["steps"] == 1
        assert mw.get_prompt_cache_summary()["tracked_threads"] == 1

    def test_shared_store_persists_across_middleware_instances_and_resets_per_thread(self):
        from types import SimpleNamespace

        from langchain_core.messages import HumanMessage, SystemMessage

        from deerflow.agents.middlewares.token_usage_middleware import (
            get_shared_prompt_cache_store,
            reset_shared_prompt_cache_store,
        )

        reset_shared_prompt_cache_store("shared-thr-1")
        reset_shared_prompt_cache_store("shared-thr-2")
        try:
            mw_run1 = TokenUsageMiddleware.from_shared_store()
            mw_run2 = TokenUsageMiddleware.from_shared_store()
            rt1 = SimpleNamespace(context={"thread_id": "shared-thr-1", "run_id": "r1"})
            rt2 = SimpleNamespace(context={"thread_id": "shared-thr-1", "run_id": "r2"})
            rt_other = SimpleNamespace(context={"thread_id": "shared-thr-2", "run_id": "r1"})
            sys_msg = SystemMessage(content="Static system prompt.")
            u1 = HumanMessage(content="Turn 1")

            mw_run1.wrap_model_call(SimpleNamespace(system_message=sys_msg, messages=[u1], runtime=rt1), lambda r: r)
            m1 = mw_run1.after_model(
                {"messages": [u1, AIMessage(content="ok", usage_metadata={"input_tokens": 1000, "output_tokens": 40, "total_tokens": 1040, "input_token_details": {"cache_read": 0}})]},
                rt1,
            )["messages"][0]

            mw_run2.wrap_model_call(SimpleNamespace(system_message=sys_msg, messages=[u1, m1], runtime=rt2), lambda r: r)
            mw_run2.after_model(
                {"messages": [u1, m1, AIMessage(content="ok2", usage_metadata={"input_tokens": 1500, "output_tokens": 60, "total_tokens": 1560, "input_token_details": {"cache_read": 1000}})]},
                rt2,
            )

            mw_run2.wrap_model_call(SimpleNamespace(system_message=sys_msg, messages=[u1], runtime=rt_other), lambda r: r)
            mw_run2.after_model(
                {"messages": [u1, AIMessage(content="other", usage_metadata={"input_tokens": 500, "output_tokens": 10, "total_tokens": 510, "input_token_details": {"cache_read": 0}})]},
                rt_other,
            )

            shared = get_shared_prompt_cache_store()
            assert shared.has_thread("shared-thr-1") is True
            s1 = shared.summary("shared-thr-1")
            assert s1["steps"] == 2
            assert s1["total_input_tokens"] == 2500
            assert s1["total_cache_read_tokens"] == 1000

            reset_shared_prompt_cache_store("shared-thr-1")
            assert shared.has_thread("shared-thr-1") is False
            assert shared.has_thread("shared-thr-2") is True
        finally:
            reset_shared_prompt_cache_store("shared-thr-1")
            reset_shared_prompt_cache_store("shared-thr-2")
