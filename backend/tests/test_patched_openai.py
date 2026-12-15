"""Tests for deerflow.models.patched_openai.PatchedChatOpenAI.

These tests verify that _restore_tool_call_signatures correctly re-injects
``thought_signature`` onto tool-call objects stored in
``additional_kwargs["tool_calls"]``, covering id-based matching, positional
fallback, camelCase keys, and several edge-cases.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from deerflow.models.patched_openai import _restore_tool_call_signatures

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

RAW_TC_SIGNED = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "web_fetch", "arguments": '{"url":"http://example.com"}'},
    "thought_signature": "SIG_A==",
}

RAW_TC_UNSIGNED = {
    "id": "call_2",
    "type": "function",
    "function": {"name": "bash", "arguments": '{"cmd":"ls"}'},
}

PAYLOAD_TC_1 = {
    "type": "function",
    "id": "call_1",
    "function": {"name": "web_fetch", "arguments": '{"url":"http://example.com"}'},
}

PAYLOAD_TC_2 = {
    "type": "function",
    "id": "call_2",
    "function": {"name": "bash", "arguments": '{"cmd":"ls"}'},
}


def _ai_msg_with_raw_tool_calls(raw_tool_calls: list[dict]) -> AIMessage:
    return AIMessage(content="", additional_kwargs={"tool_calls": raw_tool_calls})


# ---------------------------------------------------------------------------
# Core: signed tool-call restoration
# ---------------------------------------------------------------------------


def test_tool_call_signature_restored_by_id():
    """thought_signature is copied to the payload tool-call matched by id."""
    payload_msg = {"role": "assistant", "content": None, "tool_calls": [PAYLOAD_TC_1.copy()]}
    orig = _ai_msg_with_raw_tool_calls([RAW_TC_SIGNED])

    _restore_tool_call_signatures(payload_msg, orig)

    assert payload_msg["tool_calls"][0]["thought_signature"] == "SIG_A=="


def test_tool_call_signature_for_parallel_calls():
    """For parallel function calls, only the first has a signature (per Gemini spec)."""
    payload_msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [PAYLOAD_TC_1.copy(), PAYLOAD_TC_2.copy()],
    }
    orig = _ai_msg_with_raw_tool_calls([RAW_TC_SIGNED, RAW_TC_UNSIGNED])

    _restore_tool_call_signatures(payload_msg, orig)

    assert payload_msg["tool_calls"][0]["thought_signature"] == "SIG_A=="
    assert "thought_signature" not in payload_msg["tool_calls"][1]


def test_tool_call_signature_camel_case():
    """thoughtSignature (camelCase) from some gateways is also handled."""
    raw_camel = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "web_fetch", "arguments": "{}"},
        "thoughtSignature": "SIG_CAMEL==",
    }
    payload_msg = {"role": "assistant", "content": None, "tool_calls": [PAYLOAD_TC_1.copy()]}
    orig = _ai_msg_with_raw_tool_calls([raw_camel])

    _restore_tool_call_signatures(payload_msg, orig)

    assert payload_msg["tool_calls"][0]["thought_signature"] == "SIG_CAMEL=="


def test_tool_call_signature_positional_fallback():
    """When ids don't match, falls back to positional matching."""
    raw_no_id = {
        "type": "function",
        "function": {"name": "web_fetch", "arguments": "{}"},
        "thought_signature": "SIG_POS==",
    }
    payload_tc = {
        "type": "function",
        "id": "call_99",
        "function": {"name": "web_fetch", "arguments": "{}"},
    }
    payload_msg = {"role": "assistant", "content": None, "tool_calls": [payload_tc]}
    orig = _ai_msg_with_raw_tool_calls([raw_no_id])

    _restore_tool_call_signatures(payload_msg, orig)

    assert payload_tc["thought_signature"] == "SIG_POS=="


# ---------------------------------------------------------------------------
# Edge cases: no-op scenarios for tool-call signatures
# ---------------------------------------------------------------------------


def test_tool_call_no_raw_tool_calls_is_noop():
    """No change when additional_kwargs has no tool_calls."""
    payload_msg = {"role": "assistant", "content": None, "tool_calls": [PAYLOAD_TC_1.copy()]}
    orig = AIMessage(content="", additional_kwargs={})

    _restore_tool_call_signatures(payload_msg, orig)

    assert "thought_signature" not in payload_msg["tool_calls"][0]


def test_tool_call_no_payload_tool_calls_is_noop():
    """No change when payload has no tool_calls."""
    payload_msg = {"role": "assistant", "content": "just text"}
    orig = _ai_msg_with_raw_tool_calls([RAW_TC_SIGNED])

    _restore_tool_call_signatures(payload_msg, orig)

    assert "tool_calls" not in payload_msg


def test_tool_call_unsigned_raw_entries_is_noop():
    """No signature added when raw tool-calls have no thought_signature."""
    payload_msg = {"role": "assistant", "content": None, "tool_calls": [PAYLOAD_TC_2.copy()]}
    orig = _ai_msg_with_raw_tool_calls([RAW_TC_UNSIGNED])

    _restore_tool_call_signatures(payload_msg, orig)

    assert "thought_signature" not in payload_msg["tool_calls"][0]


def test_tool_call_multiple_sequential_signatures():
    """Sequential tool calls each carry their own signature."""
    raw_tc_a = {
        "id": "call_a",
        "type": "function",
        "function": {"name": "check_flight", "arguments": "{}"},
        "thought_signature": "SIG_STEP1==",
    }
    raw_tc_b = {
        "id": "call_b",
        "type": "function",
        "function": {"name": "book_taxi", "arguments": "{}"},
        "thought_signature": "SIG_STEP2==",
    }
    payload_tc_a = {"type": "function", "id": "call_a", "function": {"name": "check_flight", "arguments": "{}"}}
    payload_tc_b = {"type": "function", "id": "call_b", "function": {"name": "book_taxi", "arguments": "{}"}}
    payload_msg = {"role": "assistant", "content": None, "tool_calls": [payload_tc_a, payload_tc_b]}
    orig = _ai_msg_with_raw_tool_calls([raw_tc_a, raw_tc_b])

    _restore_tool_call_signatures(payload_msg, orig)

    assert payload_tc_a["thought_signature"] == "SIG_STEP1=="
    assert payload_tc_b["thought_signature"] == "SIG_STEP2=="


# Integration behavior for PatchedChatOpenAI is validated indirectly via
# _restore_tool_call_signatures unit coverage above.


def test_patched_openai_projects_explicit_cache_breakpoints_on_payload_copy():
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

    from deerflow.models.patched_openai import CACHE_BREAKPOINT_KEY, PatchedChatOpenAI

    messages = [
        SystemMessage(content="Static system prompt."),
        HumanMessage(content="Audit repo"),
        ToolMessage(content="compacted summary", tool_call_id="c1", additional_kwargs={CACHE_BREAKPOINT_KEY: True}),
        HumanMessage(content="Next step"),
    ]

    # Disabled by default -> payload messages remain plain strings without cache_control.
    default_model = PatchedChatOpenAI(model="qwen-plus", api_key="offline-key", use_responses_api=False)
    default_payload = default_model._get_request_payload(messages)
    assert "explicit_cache_breakpoints" not in default_payload
    assert default_payload["messages"][0]["content"] == "Static system prompt."
    assert default_payload["messages"][2]["content"] == "compacted summary"

    # Opt-in enabled -> system prompt and marked boundary message carry ephemeral cache_control.
    bp_model = PatchedChatOpenAI(model="qwen-plus", api_key="offline-key", use_responses_api=False, explicit_cache_breakpoints=True)
    bp_payload = bp_model._get_request_payload(messages)
    assert "explicit_cache_breakpoints" not in bp_payload
    assert bp_payload["messages"][0]["content"] == [{"type": "text", "text": "Static system prompt.", "cache_control": {"type": "ephemeral"}}]
    assert bp_payload["messages"][1]["content"] == "Audit repo"
    assert bp_payload["messages"][2]["content"] == [{"type": "text", "text": "compacted summary", "cache_control": {"type": "ephemeral"}}]
    assert bp_payload["messages"][3]["content"] == "Next step"
    # Original LangChain messages must never be mutated.
    assert messages[0].content == "Static system prompt."
    assert messages[2].content == "compacted summary"


def test_model_factory_passes_explicit_cache_breakpoints_only_to_supported_class():
    from deerflow.config.app_config import AppConfig
    from deerflow.config.model_config import ModelConfig
    from deerflow.config.sandbox_config import SandboxConfig
    from deerflow.models.factory import create_chat_model
    from deerflow.models.patched_openai import PatchedChatOpenAI

    app_cfg = AppConfig(
        models=[
            ModelConfig(
                name="qwen-explicit",
                use="deerflow.models.patched_openai:PatchedChatOpenAI",
                model="qwen-plus",
                api_key="offline-key",
                explicit_cache_breakpoints=True,
            ),
            ModelConfig(
                name="plain-openai",
                use="langchain_openai:ChatOpenAI",
                model="gpt-4o-mini",
                api_key="offline-key",
                explicit_cache_breakpoints=True,
            ),
        ],
        sandbox=SandboxConfig(use="deerflow.sandbox.local:LocalSandboxProvider"),
    )

    m_patched = create_chat_model("qwen-explicit", app_config=app_cfg, attach_tracing=False)
    assert isinstance(m_patched, PatchedChatOpenAI)
    assert m_patched.explicit_cache_breakpoints is True

    # Non-PatchedChatOpenAI class must not fail or receive an unknown constructor kwarg.
    m_plain = create_chat_model("plain-openai", app_config=app_cfg, attach_tracing=False)
    assert getattr(m_plain, "explicit_cache_breakpoints", False) is False
