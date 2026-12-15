"""Tests for deerflow-extension-cache-aware-context (Module B1)."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
from deerflow_extension_api import AgentScope, canonical_hash, read_tool_transforms, tool_result_source_digest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deerflow_extension_cache_aware_context import install
from deerflow_extension_cache_aware_context.pruning import (
    EPOCH_KEY,
    MARKER,
    ORIGINAL_CHARS_KEY,
    ORIGINAL_SHA256_KEY,
    STATE_KEY,
    CacheAwareContextMiddleware,
    CacheAwareOptions,
    find_eligible_candidates,
    plan_epoch_compaction,
)


def _pair(idx: int, tool_name: str, content: str, *, args: dict | None = None, status: str = "success", extra_kwargs: dict | None = None):
    cid = f"call_{idx}"
    ai = AIMessage(id=f"ai_{idx}", content="", tool_calls=[{"id": cid, "name": tool_name, "args": args or {"path": f"/w/f{idx}.py"}}])
    tm = ToolMessage(
        id=f"tm_{idx}",
        content=content,
        tool_call_id=cid,
        name=tool_name,
        status=status,
        additional_kwargs=dict(extra_kwargs or {}),
    )
    return [ai, tm]


def test_candidates_protect_skills_errors_and_recent_messages():
    big = "A" * 5000
    messages = [
        HumanMessage(id="u0", content="Audit repo"),
        *_pair(1, "read_file", big, args={"path": "/mnt/skills/public/audit/SKILL.md"}),
        *_pair(2, "read_file", big, status="error"),
        *_pair(3, "read_file", big, extra_kwargs={"deerflow_tool_meta": {"status": "partial_success"}}),
        *_pair(4, "read_file", "Error: file missing " + big),
        *_pair(5, "read_file", big),  # eligible
        *_pair(6, "write_file", big),  # non-read tool
        *_pair(7, "read_file", big),  # inside preserve_recent_messages=4
        AIMessage(id="ai_end", content="Recent reply"),
        HumanMessage(id="u_end", content="Continue"),
    ]
    opts = CacheAwareOptions(enabled=True, preserve_recent_messages=4, min_result_chars=2000)
    cands = find_eligible_candidates(messages, opts)
    assert [c.message.id for c in cands] == ["tm_5"]


def test_roi_planner_skips_unprofitable_single_cut_and_batches_profitable_epoch():
    opts = CacheAwareOptions(
        enabled=True,
        trigger_tokens=4000,
        preserve_recent_messages=4,
        min_result_chars=2000,
        cache_hit_discount_ratio=0.2,
        amortization_horizon_turns=6,
        min_net_roi_tokens=200,
    )
    # 1 tiny eligible tool followed by huge un-prunable suffix -> ROI negative -> should NOT bust cache
    unprofitable = [
        HumanMessage(id="u0", content="Start"),
        *_pair(1, "read_file", "X" * 2400),
        AIMessage(id="a_big", content="Reasoning " + "R" * 16000),
        HumanMessage(id="u1", content="More"),
        AIMessage(id="a2", content="Still thinking"),
        HumanMessage(id="u2", content="Final"),
    ]
    assert plan_epoch_compaction(unprofitable, opts) is None

    # 5 bulky read_file outputs -> batch compaction has strongly positive amortized ROI
    profitable = [HumanMessage(id="u0", content="Start")]
    for i in range(1, 6):
        profitable.extend(_pair(i, "read_file", f"file-{i}:" + "Z" * 6000))
    profitable.extend([AIMessage(id="a_tail", content="Tail"), HumanMessage(id="u_tail", content="Continue"), AIMessage(id="a_tail2", content="Ok"), HumanMessage(id="u_tail2", content="Go")])
    plan = plan_epoch_compaction(profitable, opts)
    assert plan is not None
    assert len(plan.candidates) == 5
    assert plan.net_roi_tokens > 200
    assert plan.delta_tokens > 5000


def test_middleware_stamps_sha256_enforces_epoch_cooldown_and_declares_release_policy():
    opts = CacheAwareOptions(
        enabled=True,
        trigger_tokens=4000,
        preserve_recent_messages=4,
        min_result_chars=2000,
        min_calls_between_epochs=4,
    )
    mw = CacheAwareContextMiddleware(opts)
    canonical_hash(mw.release_policy_parameters())

    raw_payload = "PAYLOAD-" + ("Q" * 6000)
    expected_sha = hashlib.sha256(raw_payload.encode("utf-8")).hexdigest()

    messages = [HumanMessage(id="u0", content="Start")]
    for i in range(1, 6):
        messages.extend(_pair(i, "read_file", raw_payload))
    messages.extend([AIMessage(id="a_t1", content="t1"), HumanMessage(id="u_t1", content="t2"), AIMessage(id="a_t2", content="t3"), HumanMessage(id="u_t2", content="t4")])

    runtime = SimpleNamespace(context={"thread_id": "t-cache"})
    update1 = mw.before_model({"messages": messages}, runtime)
    assert update1 is not None
    assert "messages" in update1
    assert len(update1["messages"]) == 5
    first_replaced = update1["messages"][0]
    assert first_replaced.additional_kwargs[MARKER] is True
    assert first_replaced.additional_kwargs[ORIGINAL_CHARS_KEY] == len(raw_payload)
    assert first_replaced.additional_kwargs[ORIGINAL_SHA256_KEY] == expected_sha
    assert first_replaced.additional_kwargs[EPOCH_KEY] == 1
    assert expected_sha[:12] in first_replaced.content

    # The host's transform trail must record the rewrite: observers classify
    # raw -> visible changes from it, never from the placeholder wording.
    trail = read_tool_transforms(first_replaced)
    assert [entry["kind"] for entry in trail] == ["cache_aware_epoch_compacted"]
    assert trail[0]["by"] == "CacheAwareContextMiddleware"
    assert trail[0]["source_sha256"] == expected_sha

    # Subsequent call during cooldown MUST NOT prune even if new bulky reads appear
    state_after = {
        "messages": [*messages, *_pair(6, "read_file", raw_payload), *_pair(7, "read_file", raw_payload)],
        STATE_KEY: update1[STATE_KEY],
    }
    update2 = mw.before_model(state_after, runtime)
    assert update2 is not None
    assert "messages" not in update2
    assert update2[STATE_KEY]["epochs_executed"] == 1


@pytest.mark.asyncio
async def test_extension_install_registers_plugin_and_lead_middleware():
    registered = {"plugin": None, "contributor": None}

    class _FakeRegistry:
        def plugin(self, contrib):
            registered["plugin"] = contrib
            return True

        def middlewares(self, contributor):
            registered["contributor"] = contributor

    install(_FakeRegistry(), {"enabled": True, "trigger_tokens": 10000, "min_calls_between_epochs": 6})
    assert registered["plugin"] is not None
    assert registered["plugin"].namespace == "community.cache-aware-context"
    status_action = registered["plugin"].backend[0]
    status = await status_action.handler({}, SimpleNamespace())
    assert status["enabled"] is True
    assert status["trigger_tokens"] == 10000

    lead_placements = registered["contributor"].contribute_middlewares(None, SimpleNamespace(scope=AgentScope.LEAD))
    sub_placements = registered["contributor"].contribute_middlewares(None, SimpleNamespace(scope=AgentScope.SUBAGENT))
    assert len(lead_placements) == 1
    assert sub_placements == ()


def test_compaction_records_extension_api_transform_trail_readable_by_observers():
    opts = CacheAwareOptions(enabled=True, trigger_tokens=4000, preserve_recent_messages=4, min_result_chars=2000)
    mw = CacheAwareContextMiddleware(opts)
    raw = "OBS-PAYLOAD-" + ("K" * 6000)
    expected_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()

    messages = [HumanMessage(id="u0", content="Start")]
    for i in range(1, 6):
        messages.extend(_pair(i, "read_file", raw))
    messages.extend([AIMessage(id="at1", content="1"), HumanMessage(id="ut1", content="2"), AIMessage(id="at2", content="3"), HumanMessage(id="ut2", content="4")])

    update = mw.before_model({"messages": messages}, SimpleNamespace(context={"thread_id": "t-obs"}))
    assert update is not None and "messages" in update
    replaced = update["messages"][0]
    trail = read_tool_transforms(replaced)
    assert len(trail) == 1
    assert trail[0]["kind"] == "cache_aware_epoch_compacted"
    assert trail[0]["by"] == "CacheAwareContextMiddleware"
    assert tool_result_source_digest(replaced) == expected_sha


def test_adaptive_stickiness_adjusts_effective_alpha_for_low_vs_high_p_hit():
    from deerflow_extension_cache_aware_context.pruning import estimate_observed_hit_probability

    def _build_history(cache_hit_ratio: float) -> list:
        # 2 modest eligible reads followed by a bulky recent un-prunable suffix:
        # under high stickiness (p_hit=0.95, alpha_eff~0.15) ROI is negative -> hold prefix;
        # under low stickiness (p_hit=0.25, alpha_eff~0.78) rebuild penalty drops -> prune profitably!
        msgs = [HumanMessage(id="u0", content="Audit")]
        # Turn 1 (cold start, skipped by p_hit estimator)
        msgs.append(
            AIMessage(
                id="ai_cold",
                content="",
                tool_calls=[{"id": "c1", "name": "read_file", "args": {"path": "/w/1.py"}}],
                usage_metadata={"input_tokens": 2000, "output_tokens": 20, "total_tokens": 2020, "input_token_details": {"cache_read": 0}},
            )
        )
        msgs.append(ToolMessage(id="tm1", content="A" * 4000, tool_call_id="c1", name="read_file", status="success"))
        for idx in range(2, 6):
            in_tok = 4000 + idx * 500
            hit_tok = int(in_tok * cache_hit_ratio)
            msgs.append(
                AIMessage(
                    id=f"ai_{idx}",
                    content="",
                    tool_calls=[{"id": f"c{idx}", "name": "read_file", "args": {"path": f"/w/{idx}.py"}}],
                    usage_metadata={"input_tokens": in_tok, "output_tokens": 20, "total_tokens": in_tok + 20, "input_token_details": {"cache_read": hit_tok}},
                )
            )
            payload = ("B" * 4000) if idx == 2 else ("C" * 5000)
            msgs.append(ToolMessage(id=f"tm_{idx}", content=payload, tool_call_id=f"c{idx}", name="read_file", status="success"))
        return msgs

    opts = CacheAwareOptions(
        enabled=True,
        trigger_tokens=3000,
        preserve_recent_messages=6,
        min_result_chars=2000,
        cache_hit_discount_ratio=0.1,
        amortization_horizon_turns=4,
        min_net_roi_tokens=200,
        adaptive_stickiness=True,
        adaptive_min_observations=3,
    )

    sticky_msgs = _build_history(0.95)
    assert estimate_observed_hit_probability(sticky_msgs, min_observations=3) == pytest.approx(0.95, abs=0.01)
    assert plan_epoch_compaction(sticky_msgs, opts) is None

    replica_miss_msgs = _build_history(0.25)
    assert estimate_observed_hit_probability(replica_miss_msgs, min_observations=3) == pytest.approx(0.25, abs=0.01)
    plan = plan_epoch_compaction(replica_miss_msgs, opts)
    assert plan is not None
    assert plan.observed_p_hit == pytest.approx(0.25, abs=0.01)
    assert plan.effective_alpha > 0.7
    assert plan.net_roi_tokens > 200


def test_real_host_extension_loader_loads_cache_aware_context():
    loader_mod = pytest.importorskip("deerflow.extensions.loader")
    stack_mod = pytest.importorskip("deerflow.extensions.stack")
    llm_err_mod = pytest.importorskip("deerflow.agents.middlewares.llm_error_handling_middleware")
    app_cfg_mod = pytest.importorskip("deerflow.config.app_config")
    sandbox_cfg_mod = pytest.importorskip("deerflow.config.sandbox_config")
    from deerflow_extension_api import AgentBuildContext

    loaded, diagnostics = loader_mod.load_extensions(
        [
            loader_mod.ExtensionSpec(
                use="deerflow_extension_cache_aware_context:install",
                config={"enabled": True, "trigger_tokens": 9000, "adaptive_stickiness": True},
            )
        ]
    )
    assert diagnostics == []
    assert len(loaded.plugins) == 1
    _ext_name, plugin = loaded.plugins[0]
    assert plugin.namespace == "community.cache-aware-context"
    assert len(loaded.middleware_contributors) == 1

    app_config = app_cfg_mod.AppConfig(sandbox=sandbox_cfg_mod.SandboxConfig(use="deerflow.sandbox.local:LocalSandboxProvider"))
    base_stack = [llm_err_mod.LLMErrorHandlingMiddleware(app_config=app_config)]
    composed = stack_mod.compose_with_extensions(
        base_stack,
        AgentScope.LEAD,
        AgentBuildContext(scope=AgentScope.LEAD, model_name="qwen-plus"),
        loaded,
    )
    # Extension middleware is mounted into the lead stack (wrapped by host isolation fence)
    assert len(composed) == 2
    assert any(
        isinstance(mw, CacheAwareContextMiddleware) or isinstance(getattr(mw, "_inner", None), CacheAwareContextMiddleware) or isinstance(getattr(mw, "inner", None), CacheAwareContextMiddleware) or "CacheAwareContextMiddleware" in repr(mw)
        for mw in composed
    )


@pytest.mark.asyncio
async def test_status_action_reports_live_compaction_telemetry_per_thread_and_aggregate():
    registered = {"plugin": None, "contributor": None}

    class _FakeRegistry:
        def plugin(self, contrib):
            registered["plugin"] = contrib
            return True

        def middlewares(self, contributor):
            registered["contributor"] = contributor

    install(
        _FakeRegistry(),
        {
            "enabled": True,
            "trigger_tokens": 4000,
            "preserve_recent_messages": 4,
            "min_result_chars": 2000,
            "min_calls_between_epochs": 4,
        },
    )
    status_action = registered["plugin"].backend[0]
    (placement,) = registered["contributor"].contribute_middlewares(None, SimpleNamespace(scope=AgentScope.LEAD))
    mw = placement.middleware

    # Build a thread with bulky old read_file outputs -> triggers epoch 1 compaction
    messages = [HumanMessage(id="u0", content="Audit")]
    for i in range(1, 6):
        messages.extend(_pair(i, "read_file", f"file-{i}-" + ("Z" * 6000)))
    messages.extend([AIMessage(id="at1", content="1"), HumanMessage(id="ut1", content="2"), AIMessage(id="at2", content="3"), HumanMessage(id="ut2", content="4")])

    rt1 = SimpleNamespace(context={"thread_id": "t-live-1"})
    upd1 = mw.before_model({"messages": messages}, rt1)
    assert upd1 is not None and "messages" in upd1

    # Next step on same thread hits cooldown
    upd2 = mw.before_model({"messages": messages, "cache_aware_compaction": upd1["cache_aware_compaction"]}, rt1)
    assert upd2 is not None and "messages" not in upd2

    # Query per-thread status
    s1 = await status_action.handler({"thread_id": "t-live-1"}, SimpleNamespace())
    tel1 = s1["telemetry"]
    assert tel1["scope"] == "t-live-1"
    assert tel1["steps_evaluated"] == 2
    assert tel1["epochs_compacted"] == 1
    assert tel1["messages_compacted"] >= 4
    assert tel1["tokens_saved_est"] > 0
    assert tel1["skipped_cooldown"] == 1
    assert tel1["last_net_roi_tokens"] > 0

    # Query aggregate status
    s_all = await status_action.handler({}, SimpleNamespace())
    assert s_all["telemetry"]["scope"] == "all"
    assert s_all["telemetry"]["tracked_threads"] == 1
    assert s_all["telemetry"]["epochs_compacted"] == 1

    # Query unseen thread returns zeros
    s_empty = await status_action.handler({"thread_id": "unseen"}, SimpleNamespace())
    assert s_empty["telemetry"]["steps_evaluated"] == 0

    # Unknown payload keys are rejected
    with pytest.raises(ValueError):
        await status_action.handler({"unexpected": 1}, SimpleNamespace())


def test_emit_cache_breakpoints_marks_latest_epoch_boundary_and_clears_stale():
    from deerflow_extension_cache_aware_context.pruning import CACHE_BREAKPOINT_KEY

    opts = CacheAwareOptions(
        enabled=True,
        trigger_tokens=4000,
        preserve_recent_messages=4,
        min_result_chars=2000,
        min_calls_between_epochs=1,
        emit_cache_breakpoints=True,
    )
    mw = CacheAwareContextMiddleware(opts)

    messages = [HumanMessage(id="u0", content="Audit")]
    for i in range(1, 6):
        messages.extend(_pair(i, "read_file", f"file-{i}-" + ("X" * 6000)))
    messages.extend([AIMessage(id="at1", content="1"), HumanMessage(id="ut1", content="2"), AIMessage(id="at2", content="3"), HumanMessage(id="ut2", content="4")])

    rt = SimpleNamespace(context={"thread_id": "t-bp-1"})
    upd1 = mw.before_model({"messages": messages}, rt)
    assert upd1 is not None
    bp1_id = upd1["cache_aware_compaction"]["last_breakpoint_message_id"]
    assert bp1_id is not None

    # Apply replacements onto conversation state and confirm exactly one breakpoint exists.
    by_id = {m.id: m for m in upd1["messages"]}
    messages = [by_id.get(m.id, m) for m in messages]
    marked_after_e1 = [m.id for m in messages if (m.additional_kwargs or {}).get(CACHE_BREAKPOINT_KEY) is True]
    assert marked_after_e1 == [bp1_id]

    # Add more bulky reads to trigger Epoch 2 -> stale breakpoint cleared, only new boundary marked.
    for i in range(6, 11):
        messages.extend(_pair(i, "read_file", f"file-{i}-" + ("Y" * 6000)))
    messages.extend([AIMessage(id="at3", content="5"), HumanMessage(id="ut3", content="6"), AIMessage(id="at4", content="7"), HumanMessage(id="ut4", content="8")])

    upd2 = mw.before_model({"messages": messages, "cache_aware_compaction": upd1["cache_aware_compaction"]}, rt)
    assert upd2 is not None
    bp2_id = upd2["cache_aware_compaction"]["last_breakpoint_message_id"]
    assert bp2_id is not None and bp2_id != bp1_id
    by_id2 = {m.id: m for m in upd2["messages"]}
    messages = [by_id2.get(m.id, m) for m in messages]
    marked_after_e2 = [m.id for m in messages if (m.additional_kwargs or {}).get(CACHE_BREAKPOINT_KEY) is True]
    assert marked_after_e2 == [bp2_id]
