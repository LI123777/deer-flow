"""Patched ChatOpenAI that preserves thought_signature for Gemini thinking models.

When using Gemini with thinking enabled via an OpenAI-compatible gateway (e.g.
Vertex AI, Google AI Studio, or any proxy), the API requires that the
``thought_signature`` field on tool-call objects is echoed back verbatim in
every subsequent request.

The OpenAI-compatible gateway stores the raw tool-call dicts (including
``thought_signature``) in ``additional_kwargs["tool_calls"]``, but standard
``langchain_openai.ChatOpenAI`` only serialises the standard fields (``id``,
``type``, ``function``) into the outgoing payload, silently dropping the
signature.  That causes an HTTP 400 ``INVALID_ARGUMENT`` error:

    Unable to submit request because function call `<tool>` in the N. content
    block is missing a `thought_signature`.

This module fixes the problem by overriding ``_get_request_payload`` to
re-inject tool-call signatures back into the outgoing payload for any assistant
message that originally carried them.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage

from deerflow.models.assistant_payload_replay import restore_assistant_payloads
from deerflow.models.openai_response import GuardedChatOpenAI

CACHE_BREAKPOINT_KEY = "deerflow_cache_breakpoint"
_MAX_EXPLICIT_CACHE_BREAKPOINTS = 4


class PatchedChatOpenAI(GuardedChatOpenAI):
    """ChatOpenAI with ``thought_signature`` preservation for Gemini thinking via OpenAI gateway.

    When using Gemini with thinking enabled via an OpenAI-compatible gateway,
    the API expects ``thought_signature`` to be present on tool-call objects in
    multi-turn conversations.  This patched version restores those signatures
    from ``AIMessage.additional_kwargs["tool_calls"]`` into the serialised
    request payload before it is sent to the API.

    Optionally, when ``explicit_cache_breakpoints=True``, translates non-invasive
    ``additional_kwargs["deerflow_cache_breakpoint"]`` markers (and the leading
    system message) onto outgoing payload copies as
    ``cache_control: {"type": "ephemeral"}`` blocks without mutating stored
    messages or checkpoints.

    See the Gemini example in ``config.example.yaml`` for Google's official
    OpenAI-compatible endpoint and its reasoning configuration.
    """

    explicit_cache_breakpoints: bool = False

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        """Get request payload with ``thought_signature`` preserved on tool-call objects.

        Overrides the parent method to re-inject ``thought_signature`` fields
        on tool-call objects that were stored in
        ``additional_kwargs["tool_calls"]`` by LangChain but dropped during
        serialisation.
        """
        # Capture the original LangChain messages *before* conversion so we can
        # access fields that the serialiser might drop.
        original_messages = self._convert_input(input_).to_messages()

        # Obtain the base payload from the parent implementation.
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)

        restore_assistant_payloads(payload.get("messages", []), original_messages, _restore_tool_call_signatures)
        if self.explicit_cache_breakpoints:
            _apply_explicit_cache_breakpoints(
                payload.get("messages", []),
                original_messages,
                max_breakpoints=_MAX_EXPLICIT_CACHE_BREAKPOINTS,
            )

        return payload


def _attach_ephemeral_cache_control(payload_msg: dict[str, Any]) -> bool:
    """Attach ``cache_control: {'type': 'ephemeral'}`` to *payload_msg* in place on the outgoing copy.

    Returns ``True`` when a breakpoint was attached, ``False`` if the message had
    no eligible text block (e.g. empty content or thinking-only blocks).
    """
    content = payload_msg.get("content")
    if isinstance(content, str):
        if not content:
            return False
        payload_msg["content"] = [
            {
                "type": "text",
                "text": content,
                "cache_control": {"type": "ephemeral"},
            }
        ]
        return True
    if isinstance(content, list) and content:
        cloned = [dict(block) if isinstance(block, dict) else block for block in content]
        for idx in range(len(cloned) - 1, -1, -1):
            block = cloned[idx]
            if isinstance(block, dict) and block.get("type") == "text":
                block["cache_control"] = {"type": "ephemeral"}
                payload_msg["content"] = cloned
                return True
    return False


def _apply_explicit_cache_breakpoints(
    payload_messages: list[dict[str, Any]],
    original_messages: list[BaseMessage],
    *,
    max_breakpoints: int = _MAX_EXPLICIT_CACHE_BREAKPOINTS,
) -> None:
    """Project explicit cache breakpoints onto serialized OpenAI-compatible message dicts.

    Selects at most *max_breakpoints* targets: the leading system message (when
    present) plus the most recent messages stamped with
    ``additional_kwargs["deerflow_cache_breakpoint"] = True``. Operates strictly
    on the outgoing payload list without mutating *original_messages*.
    """
    if not payload_messages or max_breakpoints <= 0:
        return

    candidate_indices: list[int] = []
    if payload_messages[0].get("role") in ("system", "developer"):
        candidate_indices.append(0)

    marked_indices: list[int] = []
    for idx, (payload_msg, orig_msg) in enumerate(zip(payload_messages, original_messages, strict=False)):
        if idx in candidate_indices:
            continue
        extra = getattr(orig_msg, "additional_kwargs", None)
        if isinstance(extra, dict) and extra.get(CACHE_BREAKPOINT_KEY) is True:
            marked_indices.append(idx)

    remaining = max(0, max_breakpoints - len(candidate_indices))
    selected = [*candidate_indices, *marked_indices[-remaining:]] if remaining > 0 else candidate_indices[:max_breakpoints]
    for idx in selected:
        _attach_ephemeral_cache_control(payload_messages[idx])


def _restore_tool_call_signatures(payload_msg: dict, orig_msg: AIMessage) -> None:
    """Re-inject ``thought_signature`` onto tool-call objects in *payload_msg*.

    When the Gemini OpenAI-compatible gateway returns a response with function
    calls, each tool-call object may carry a ``thought_signature``.  LangChain
    stores the raw tool-call dicts in ``additional_kwargs["tool_calls"]`` but
    only serialises the standard fields (``id``, ``type``, ``function``) into
    the outgoing payload, silently dropping the signature.

    This function matches raw tool-call entries (by ``id``, falling back to
    positional order) and copies the signature back onto the serialised
    payload entries.
    """
    raw_tool_calls: list[dict] = orig_msg.additional_kwargs.get("tool_calls") or []
    payload_tool_calls: list[dict] = payload_msg.get("tool_calls") or []

    if not raw_tool_calls or not payload_tool_calls:
        return

    # Build an id → raw_tc lookup for efficient matching.
    raw_by_id: dict[str, dict] = {}
    for raw_tc in raw_tool_calls:
        tc_id = raw_tc.get("id")
        if tc_id:
            raw_by_id[tc_id] = raw_tc

    for idx, payload_tc in enumerate(payload_tool_calls):
        # Try matching by id first, then fall back to positional.
        raw_tc = raw_by_id.get(payload_tc.get("id", ""))
        if raw_tc is None and idx < len(raw_tool_calls):
            raw_tc = raw_tool_calls[idx]

        if raw_tc is None:
            continue

        # The gateway may use either snake_case or camelCase.
        sig = raw_tc.get("thought_signature") or raw_tc.get("thoughtSignature")
        if sig:
            payload_tc["thought_signature"] = sig
