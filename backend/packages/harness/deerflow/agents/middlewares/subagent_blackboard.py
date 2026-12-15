"""Thread-scoped cross-subagent failure & stagnation advisory blackboard.

When one agent (lead or subagent) hits a verified repeating environmental dead
end (e.g. ``ModuleNotFoundError``, ``HTTP_403``), publishing only the
*normalized error signature* and *normalized target signature* lets sibling
subagents on the same thread skip the identical dead end without burning extra
turns or busting the system prompt KV prefix cache.

Security & prompt-cache invariants:
- Never stores raw tool output or user-supplied text — only framework-normalized
  tool names, error class labels, and sanitized target tokens.
- Injects advisories strictly as a transient trailing ``HumanMessage`` on the
  outgoing model request copy (never mutates ``SystemMessage`` or checkpoint
  state), preserving Turn-1 KV prefix cache and OpenAI/Anthropic tool pairing.
- Automatically invalidates workspace-scoped advisories whenever any file write
  succeeds on the thread so resolved bugs never linger as stale warnings.
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, override

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import ModelCallResult
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

_WORKSPACE_TOOLS = frozenset({"bash", "bash_tool", "read_file", "grep", "glob", "ls"})
_FILE_WRITE_TOOLS = frozenset({"write_file", "str_replace"})
_SAFE_LABEL_RE = re.compile(r"[^A-Za-z0-9_.:/\- ]+")
_MAX_TARGET_CHARS = 80


def _sanitize_label(value: str | None, *, max_len: int = _MAX_TARGET_CHARS) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = _SAFE_LABEL_RE.sub("", value).strip()
    if not cleaned:
        return None
    return cleaned[:max_len]


@dataclass(frozen=True, slots=True)
class FailureAdvisory:
    """Compact, sanitized negative-evidence entry shared across a thread."""

    tool_name: str
    error_signature: str
    target_signature: str | None
    detection_layer: str
    source_run_id: str | None
    scope: str  # "workspace" | "remote"
    recorded_at: float

    @property
    def dedupe_key(self) -> tuple[str, str, str | None]:
        if self.tool_name in {"bash", "bash_tool"}:
            return (self.tool_name, self.error_signature, None)
        return (self.tool_name, self.error_signature, self.target_signature)


class SubagentFailureBlackboard:
    """Bounded thread-scoped LRU store of normalized failure advisories."""

    def __init__(
        self,
        *,
        max_tracked_threads: int = 100,
        max_entries_per_thread: int = 16,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._max_threads = max(1, max_tracked_threads)
        self._max_entries = max(1, max_entries_per_thread)
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._threads: OrderedDict[str, OrderedDict[tuple[str, str, str | None], FailureAdvisory]] = OrderedDict()

    def record(
        self,
        thread_id: str,
        *,
        tool_name: str,
        error_signature: str,
        target_signature: str | None = None,
        detection_layer: str = "error_stagnation",
        source_run_id: str | None = None,
    ) -> FailureAdvisory | None:
        safe_tool = _sanitize_label(tool_name, max_len=48)
        safe_err = _sanitize_label(error_signature, max_len=64)
        if not safe_tool or not safe_err:
            return None
        safe_target = _sanitize_label(target_signature, max_len=_MAX_TARGET_CHARS)
        safe_layer = _sanitize_label(detection_layer, max_len=32) or "stagnation"
        scope = "workspace" if safe_tool in _WORKSPACE_TOOLS else "remote"
        advisory = FailureAdvisory(
            tool_name=safe_tool,
            error_signature=safe_err,
            target_signature=safe_target,
            detection_layer=safe_layer,
            source_run_id=source_run_id,
            scope=scope,
            recorded_at=self._clock(),
        )
        with self._lock:
            bucket = self._threads.get(thread_id)
            if bucket is None:
                bucket = OrderedDict()
                self._threads[thread_id] = bucket
            else:
                self._threads.move_to_end(thread_id)
            while len(self._threads) > self._max_threads:
                self._threads.popitem(last=False)

            bucket[advisory.dedupe_key] = advisory
            bucket.move_to_end(advisory.dedupe_key)
            while len(bucket) > self._max_entries:
                bucket.popitem(last=False)
        return advisory

    def list_advisories(
        self,
        thread_id: str,
        *,
        exclude_run_id: str | None = None,
    ) -> list[FailureAdvisory]:
        with self._lock:
            bucket = self._threads.get(thread_id)
            if not bucket:
                return []
            items = list(bucket.values())
        if exclude_run_id is not None:
            items = [item for item in items if item.source_run_id != exclude_run_id]
        return items

    def invalidate_workspace(self, thread_id: str) -> int:
        """Drop workspace-scoped advisories after a file modification on *thread_id*."""
        removed = 0
        with self._lock:
            bucket = self._threads.get(thread_id)
            if not bucket:
                return 0
            for key in [k for k, v in bucket.items() if v.scope == "workspace"]:
                bucket.pop(key, None)
                removed += 1
            if not bucket:
                self._threads.pop(thread_id, None)
        return removed

    def reset(self, thread_id: str | None = None) -> None:
        with self._lock:
            if thread_id is None:
                self._threads.clear()
            else:
                self._threads.pop(thread_id, None)


_SHARED_BLACKBOARD_LOCK = threading.Lock()
_SHARED_BLACKBOARD: SubagentFailureBlackboard | None = None


def get_shared_subagent_blackboard(
    *,
    max_tracked_threads: int = 100,
    max_entries_per_thread: int = 16,
) -> SubagentFailureBlackboard:
    global _SHARED_BLACKBOARD
    with _SHARED_BLACKBOARD_LOCK:
        if _SHARED_BLACKBOARD is None:
            _SHARED_BLACKBOARD = SubagentFailureBlackboard(
                max_tracked_threads=max_tracked_threads,
                max_entries_per_thread=max_entries_per_thread,
            )
        return _SHARED_BLACKBOARD


def peek_shared_subagent_blackboard() -> SubagentFailureBlackboard | None:
    with _SHARED_BLACKBOARD_LOCK:
        return _SHARED_BLACKBOARD


def reset_shared_subagent_blackboard(thread_id: str | None = None) -> None:
    board = peek_shared_subagent_blackboard()
    if board is not None:
        board.reset(thread_id=thread_id)


def _format_advisories(advisories: list[FailureAdvisory]) -> str:
    lines = [
        "<subagent-advisory>",
        "Known environmental dead ends already hit by sibling agents on this thread (skip repeating unless resolved):",
    ]
    for item in advisories:
        target_part = f" target={item.target_signature}" if item.target_signature else ""
        lines.append(f"- tool={item.tool_name} error={item.error_signature}{target_part} ({item.detection_layer})")
    lines.append("</subagent-advisory>")
    return "\n".join(lines)


class SubagentBlackboardMiddleware(AgentMiddleware[AgentState]):
    """Injects thread-shared failure advisories into trailing request HumanMessage without mutating SystemMessage."""

    def __init__(
        self,
        *,
        blackboard: SubagentFailureBlackboard | None = None,
        max_advisories_injected: int = 8,
    ) -> None:
        super().__init__()
        self._blackboard = blackboard or get_shared_subagent_blackboard()
        self._max_advisories_injected = max(1, max_advisories_injected)

    def release_policy_parameters(self) -> dict[str, object]:
        return {
            "policy": "cross_subagent_failure_blackboard_v1",
            "max_advisories_injected": self._max_advisories_injected,
        }

    @staticmethod
    def _thread_and_run_id(runtime: Any) -> tuple[str, str | None]:
        ctx = getattr(runtime, "context", None)
        if isinstance(ctx, dict):
            tid = str(ctx.get("thread_id") or "default")
            rid = ctx.get("run_id")
            return tid, str(rid) if rid is not None else None
        return "default", None

    def _project_request(self, request: ModelRequest) -> ModelRequest:
        thread_id, run_id = self._thread_and_run_id(getattr(request, "runtime", None))
        advisories = self._blackboard.list_advisories(thread_id, exclude_run_id=run_id)
        if not advisories:
            return request
        selected = advisories[-self._max_advisories_injected :]
        advisory_msg = HumanMessage(content=_format_advisories(selected), name="subagent_advisory")
        return request.override(messages=[*request.messages, advisory_msg])

    def _maybe_invalidate_after_write(self, request: ToolCallRequest, result: ToolMessage | Command) -> None:
        tool_name = str(request.tool_call.get("name") or "")
        if tool_name not in _FILE_WRITE_TOOLS:
            return
        if isinstance(result, ToolMessage) and getattr(result, "status", "success") == "error":
            return
        thread_id, _ = self._thread_and_run_id(getattr(request, "runtime", None))
        self._blackboard.invalidate_workspace(thread_id)

    @override
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        return handler(self._project_request(request))

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        return await handler(self._project_request(request))

    @override
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        result = handler(request)
        self._maybe_invalidate_after_write(request, result)
        return result

    @override
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        result = await handler(request)
        self._maybe_invalidate_after_write(request, result)
        return result
