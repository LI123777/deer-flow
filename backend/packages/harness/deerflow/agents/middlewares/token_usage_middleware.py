"""Middleware for logging token usage and annotating step attribution."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, override

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.todo import Todo
from langchain.agents.middleware.types import ModelCallResult, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.runtime import Runtime

from deerflow.agents.middlewares.tool_transform_meta import read_tool_transforms
from deerflow.subagents.status_contract import SUBAGENT_TOKEN_USAGE_KEY, normalize_token_usage

logger = logging.getLogger(__name__)

TOKEN_USAGE_ATTRIBUTION_KEY = "token_usage_attribution"
SUBAGENT_TOKEN_USAGE_ATTRIBUTED_KEY = "subagent_token_usage_attributed"
PROMPT_CACHE_METRICS_KEY = "prompt_cache_metrics"

_CACHE_BUST_MIN_INPUT_TOKENS = 1024
_CACHE_BUST_PRIOR_HIT_FLOOR = 0.40
_CACHE_BUST_DROP_THRESHOLD = 0.35


def _extract_cache_read_tokens(message: AIMessage) -> int:
    """Read provider-normalized cache-hit input tokens (Qwen, DeepSeek, OpenAI, Anthropic)."""
    usage = getattr(message, "usage_metadata", None) or {}
    details = usage.get("input_token_details") or {}
    raw = details.get("cache_read")
    if isinstance(raw, int) and raw > 0:
        return raw
    resp_meta = getattr(message, "response_metadata", None) or {}
    tok_usage = resp_meta.get("token_usage") or {}
    ptd = tok_usage.get("prompt_tokens_details") or {}
    for candidate in (ptd.get("cached_tokens"), tok_usage.get("cached_tokens"), tok_usage.get("prompt_cache_hit_tokens")):
        if isinstance(candidate, int) and candidate > 0:
            return candidate
    return 0


def _message_prefix_fingerprint(message: Any) -> tuple[str, str, str | None]:
    """Return ``(digest16, message_type, latest_transform_tag)`` for prefix diffing."""
    msg_type = str(getattr(message, "type", type(message).__name__))
    payload: dict[str, Any] = {
        "type": msg_type,
        "content": getattr(message, "content", None),
    }
    if isinstance(message, AIMessage) and message.tool_calls:
        payload["tool_calls"] = [{"id": tc.get("id"), "name": tc.get("name"), "args": tc.get("args")} for tc in message.tool_calls]
    if isinstance(message, ToolMessage):
        payload["tool_call_id"] = message.tool_call_id
        payload["name"] = message.name

    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    transforms = read_tool_transforms(message)
    transform_tag: str | None = None
    if transforms:
        latest = transforms[-1]
        by = str(latest.get("by") or "unknown")
        kind = str(latest.get("kind") or "transformed")
        transform_tag = f"{by}:{kind}"
    return digest, msg_type, transform_tag


def _snapshot_request_prefix(request: ModelRequest) -> list[tuple[str, str, str | None]]:
    """Capture model-visible message fingerprints including system_message at index 0."""
    entries: list[tuple[str, str, str | None]] = []
    system_message = getattr(request, "system_message", None)
    if system_message is not None:
        entries.append(_message_prefix_fingerprint(system_message))
    for msg in getattr(request, "messages", ()) or ():
        entries.append(_message_prefix_fingerprint(msg))
    return entries


def _diff_prefix_snapshots(
    prev: list[tuple[str, str, str | None]] | None,
    curr: list[tuple[str, str, str | None]],
) -> dict[str, Any]:
    """Compare consecutive model-request prefixes and classify any divergence."""
    if prev is None:
        return {
            "prefix_preserved": None,
            "first_diverged_index": None,
            "suspected_cause": None,
        }

    common = 0
    for a, b in zip(prev, curr, strict=False):
        if a[0] == b[0]:
            common += 1
        else:
            break

    if common >= len(prev):
        return {
            "prefix_preserved": True,
            "first_diverged_index": None,
            "suspected_cause": None,
        }

    if common >= len(curr):
        cause = "history_truncated"
    elif curr[common][1] == "system" or prev[common][1] == "system":
        cause = "system_message_mutated"
    elif curr[common][2] is not None:
        cause = f"tool_transform:{curr[common][2]}"
    else:
        cause = "prefix_message_mutated"

    return {
        "prefix_preserved": False,
        "first_diverged_index": common,
        "suspected_cause": cause,
    }


def _build_prompt_cache_metrics(
    messages: list[Any],
    current: AIMessage,
    *,
    prefix_diff: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compute per-step prompt-cache hit rate and cache-bust attribution."""
    usage = getattr(current, "usage_metadata", None)
    if not isinstance(usage, dict):
        return None
    input_tokens = int(usage.get("input_tokens", 0) or 0)
    output_tokens = int(usage.get("output_tokens", 0) or 0)
    if input_tokens <= 0:
        return None
    cache_read = min(input_tokens, _extract_cache_read_tokens(current))
    cache_miss = max(0, input_tokens - cache_read)
    hit_rate = round(cache_read / input_tokens, 4)

    prev_hit_rate: float | None = None
    for prior in reversed(messages[:-1]):
        if not isinstance(prior, AIMessage):
            continue
        prior_kwargs = getattr(prior, "additional_kwargs", None) or {}
        prior_metrics = prior_kwargs.get(PROMPT_CACHE_METRICS_KEY)
        if isinstance(prior_metrics, dict) and isinstance(prior_metrics.get("cache_hit_rate"), (int, float)):
            prev_hit_rate = float(prior_metrics["cache_hit_rate"])
            break
        prior_usage = getattr(prior, "usage_metadata", None)
        if isinstance(prior_usage, dict) and int(prior_usage.get("input_tokens", 0) or 0) > 0:
            prior_in = int(prior_usage["input_tokens"])
            prev_hit_rate = min(prior_in, _extract_cache_read_tokens(prior)) / prior_in
            break

    cache_bust_suspected = prev_hit_rate is not None and input_tokens >= _CACHE_BUST_MIN_INPUT_TOKENS and prev_hit_rate >= _CACHE_BUST_PRIOR_HIT_FLOOR and (prev_hit_rate - hit_rate) >= _CACHE_BUST_DROP_THRESHOLD

    prefix_preserved = prefix_diff.get("prefix_preserved") if isinstance(prefix_diff, dict) else None
    first_diverged_index = prefix_diff.get("first_diverged_index") if isinstance(prefix_diff, dict) else None
    suspected_cause = prefix_diff.get("suspected_cause") if isinstance(prefix_diff, dict) else None
    if cache_bust_suspected and prefix_preserved is True and suspected_cause is None:
        suspected_cause = "provider_replica_miss"

    return {
        "version": 1,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read,
        "cache_miss_tokens": cache_miss,
        "cache_hit_rate": hit_rate,
        "previous_cache_hit_rate": round(prev_hit_rate, 4) if prev_hit_rate is not None else None,
        "cache_bust_suspected": cache_bust_suspected,
        "prefix_preserved": prefix_preserved,
        "first_diverged_index": first_diverged_index,
        "suspected_cause": suspected_cause,
    }


def summarize_prompt_cache_economics(
    messages: list[Any],
    *,
    input_per_million: float = 0.8,
    input_cache_hit_per_million: float = 0.16,
    output_per_million: float = 2.0,
    currency: str = "CNY",
) -> dict[str, Any]:
    """Aggregate run-level prompt-cache hit rate, suspected busts, and effective billed cost."""
    total_in = 0
    total_hit = 0
    total_out = 0
    bust_steps: list[int] = []
    bust_causes: dict[str, int] = defaultdict(int)
    ai_step = 0
    prev_rate: float | None = None

    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        usage = getattr(msg, "usage_metadata", None)
        if not isinstance(usage, dict):
            continue
        in_tok = int(usage.get("input_tokens", 0) or 0)
        out_tok = int(usage.get("output_tokens", 0) or 0)
        if in_tok <= 0 and out_tok <= 0:
            continue
        ai_step += 1
        hit_tok = min(in_tok, _extract_cache_read_tokens(msg))
        rate = (hit_tok / in_tok) if in_tok > 0 else 0.0
        kwargs = getattr(msg, "additional_kwargs", None) or {}
        stamped = kwargs.get(PROMPT_CACHE_METRICS_KEY)
        is_bust = (
            bool(stamped.get("cache_bust_suspected"))
            if isinstance(stamped, dict) and "cache_bust_suspected" in stamped
            else (prev_rate is not None and in_tok >= _CACHE_BUST_MIN_INPUT_TOKENS and prev_rate >= _CACHE_BUST_PRIOR_HIT_FLOOR and (prev_rate - rate) >= _CACHE_BUST_DROP_THRESHOLD)
        )
        if is_bust:
            bust_steps.append(ai_step)
            cause = stamped.get("suspected_cause") if isinstance(stamped, dict) else None
            bust_causes[str(cause or "unknown")] += 1
        total_in += in_tok
        total_hit += hit_tok
        total_out += out_tok
        prev_rate = rate

    total_miss = max(0, total_in - total_hit)
    effective_cost = (total_miss * input_per_million + total_hit * input_cache_hit_per_million + total_out * output_per_million) / 1_000_000.0
    uncached_cost = (total_in * input_per_million + total_out * output_per_million) / 1_000_000.0
    return {
        "steps": ai_step,
        "total_input_tokens": total_in,
        "total_cache_read_tokens": total_hit,
        "total_cache_miss_tokens": total_miss,
        "total_output_tokens": total_out,
        "overall_cache_hit_rate": round((total_hit / total_in) if total_in > 0 else 0.0, 4),
        "cache_bust_count": len(bust_steps),
        "cache_bust_steps": bust_steps,
        "bust_causes": dict(bust_causes),
        "effective_cost": round(effective_cost, 6),
        "uncached_baseline_cost": round(uncached_cost, 6),
        "cache_savings": round(max(0.0, uncached_cost - effective_cost), 6),
        "currency": currency,
    }


def _string_arg(value: Any) -> str | None:
    if isinstance(value, str):
        normalized = value.strip()
        return normalized or None
    return None


def _normalize_todos(value: Any) -> list[Todo]:
    if not isinstance(value, list):
        return []

    normalized: list[Todo] = []
    for item in value:
        if not isinstance(item, dict):
            continue

        todo: Todo = {}
        content = _string_arg(item.get("content"))
        status = item.get("status")

        if content is not None:
            todo["content"] = content
        if isinstance(status, str) and status in {"pending", "in_progress", "completed", "blocked", "waiting"}:
            todo["status"] = status

        normalized.append(todo)

    return normalized


def _todo_action_kind(previous: Todo | None, current: Todo) -> str:
    status = current.get("status")
    previous_content = previous.get("content") if previous else None
    current_content = current.get("content")

    if previous is None:
        if status == "completed":
            return "todo_complete"
        if status == "in_progress":
            return "todo_start"
        return "todo_update"

    if previous_content != current_content:
        return "todo_update"

    if status == "completed":
        return "todo_complete"
    if status == "in_progress":
        return "todo_start"
    return "todo_update"


def _build_todo_actions(previous_todos: list[Todo], next_todos: list[Todo]) -> list[dict[str, Any]]:
    # This is the single source of truth for precise write_todos token
    # attribution. The frontend intentionally falls back to a generic
    # "Update to-do list" label when this metadata is missing or malformed.
    previous_by_content: dict[str, list[tuple[int, Todo]]] = defaultdict(list)
    matched_previous_indices: set[int] = set()

    for index, todo in enumerate(previous_todos):
        content = todo.get("content")
        if isinstance(content, str) and content:
            previous_by_content[content].append((index, todo))

    actions: list[dict[str, Any]] = []

    for index, todo in enumerate(next_todos):
        content = todo.get("content")
        if not isinstance(content, str) or not content:
            continue

        previous_match: Todo | None = None
        content_matches = previous_by_content.get(content)
        if content_matches:
            while content_matches and content_matches[0][0] in matched_previous_indices:
                content_matches.pop(0)
            if content_matches:
                previous_index, previous_match = content_matches.pop(0)
                matched_previous_indices.add(previous_index)

        if previous_match is None and content not in previous_by_content and index < len(previous_todos) and index not in matched_previous_indices:
            previous_match = previous_todos[index]
            matched_previous_indices.add(index)

        if previous_match is not None:
            previous_content = previous_match.get("content")
            previous_status = previous_match.get("status")
            if previous_content == content and previous_status == todo.get("status"):
                continue

        actions.append(
            {
                "kind": _todo_action_kind(previous_match, todo),
                "content": content,
            }
        )

    for index, todo in enumerate(previous_todos):
        if index in matched_previous_indices:
            continue

        content = todo.get("content")
        if not isinstance(content, str) or not content:
            continue

        actions.append(
            {
                "kind": "todo_remove",
                "content": content,
            }
        )

    return actions


def _describe_tool_call(tool_call: dict[str, Any], todos: list[Todo]) -> list[dict[str, Any]]:
    name = _string_arg(tool_call.get("name")) or "unknown"
    args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}
    tool_call_id = _string_arg(tool_call.get("id"))

    if name == "write_todos":
        next_todos = _normalize_todos(args.get("todos"))
        actions = _build_todo_actions(todos, next_todos)
        if not actions:
            return [
                {
                    "kind": "tool",
                    "tool_name": name,
                    "tool_call_id": tool_call_id,
                }
            ]
        return [
            {
                **action,
                "tool_call_id": tool_call_id,
            }
            for action in actions
        ]

    if name == "task":
        return [
            {
                "kind": "subagent",
                "description": _string_arg(args.get("description")),
                "subagent_type": _string_arg(args.get("subagent_type")),
                "tool_call_id": tool_call_id,
            }
        ]

    if name in {"web_search", "image_search"}:
        query = _string_arg(args.get("query"))
        return [
            {
                "kind": "search",
                "tool_name": name,
                "query": query,
                "tool_call_id": tool_call_id,
            }
        ]

    if name == "present_files":
        return [
            {
                "kind": "present_files",
                "tool_call_id": tool_call_id,
            }
        ]

    if name == "ask_clarification":
        return [
            {
                "kind": "clarification",
                "tool_call_id": tool_call_id,
            }
        ]

    return [
        {
            "kind": "tool",
            "tool_name": name,
            "description": _string_arg(args.get("description")),
            "tool_call_id": tool_call_id,
        }
    ]


def _infer_step_kind(message: AIMessage, actions: list[dict[str, Any]]) -> str:
    if actions:
        first_kind = actions[0].get("kind")
        if len(actions) == 1 and first_kind in {"todo_start", "todo_complete", "todo_update", "todo_remove"}:
            return "todo_update"
        if len(actions) == 1 and first_kind == "subagent":
            return "subagent_dispatch"
        return "tool_batch"

    if message.content:
        return "final_answer"
    return "thinking"


def _has_tool_call(message: AIMessage, tool_call_id: str) -> bool:
    """Return True if the AIMessage contains a tool_call with the given id."""
    for tc in message.tool_calls or []:
        if isinstance(tc, dict):
            if tc.get("id") == tool_call_id:
                return True
        elif hasattr(tc, "id") and tc.id == tool_call_id:
            return True
    return False


def _subagent_usage_from_tool_message(message: ToolMessage) -> dict[str, int] | None:
    """Read validated subagent usage from the current run's message state."""
    additional_kwargs = getattr(message, "additional_kwargs", None)
    if not isinstance(additional_kwargs, dict):
        return None
    if additional_kwargs.get(SUBAGENT_TOKEN_USAGE_ATTRIBUTED_KEY) is True:
        return None
    return normalize_token_usage(additional_kwargs.get(SUBAGENT_TOKEN_USAGE_KEY))


def _build_attribution(message: AIMessage, todos: Any) -> dict[str, Any]:
    tool_calls = getattr(message, "tool_calls", None) or []
    actions: list[dict[str, Any]] = []
    # ``todos`` is the stored channel value: checkpoint writes and direct
    # integrations can Overwrite it with any shape, so normalize it before
    # reading entries instead of trusting the write_todos shape.
    current_todos = _normalize_todos(todos)

    for raw_tool_call in tool_calls:
        if not isinstance(raw_tool_call, dict):
            continue

        described_actions = _describe_tool_call(raw_tool_call, current_todos)
        actions.extend(described_actions)

        if raw_tool_call.get("name") == "write_todos":
            args = raw_tool_call.get("args") if isinstance(raw_tool_call.get("args"), dict) else {}
            current_todos = _normalize_todos(args.get("todos"))

    tool_call_ids: list[str] = []
    for tool_call in tool_calls:
        if not isinstance(tool_call, dict):
            continue

        tool_call_id = _string_arg(tool_call.get("id"))
        if tool_call_id is not None:
            tool_call_ids.append(tool_call_id)

    return {
        # Schema changes should remain additive where possible so older
        # frontends can ignore unknown fields and fall back safely.
        "version": 1,
        "kind": _infer_step_kind(message, actions),
        "shared_attribution": len(actions) > 1,
        "tool_call_ids": tool_call_ids,
        "actions": actions,
    }


def _add_subagent_usage(message: AIMessage, usage: dict[str, int]) -> AIMessage:
    previous = message.usage_metadata or {}
    merged = {
        **previous,
        "input_tokens": previous.get("input_tokens", 0) + usage["input_tokens"],
        "output_tokens": previous.get("output_tokens", 0) + usage["output_tokens"],
        "total_tokens": previous.get("total_tokens", 0) + usage["total_tokens"],
    }
    return message.model_copy(update={"usage_metadata": merged})


def attribute_deferred_subagent_usage(messages: list[Any], deferred: list[tuple[str, dict[str, int]]]) -> list[AIMessage]:
    """Return AIMessage copies carrying usage of subagents that outlived their ToolMessage.

    A steered task's pending ToolMessage is no longer next to the latest
    AIMessage and its receipt is a HumanMessage, so the terminal-message walk
    below cannot see this usage. The caller owns delivering each entry once.
    """
    updates: dict[int, AIMessage] = {}
    indexes = [idx for idx in range(len(messages) - 1, -1, -1) if isinstance(messages[idx], AIMessage)]
    for tool_call_id, usage in deferred:
        # Compaction can drop the dispatch, so fall back to the newest AIMessage.
        target = next((idx for idx in indexes if _has_tool_call(messages[idx], tool_call_id)), indexes[0] if indexes else None)
        if target is None:
            logger.warning("Token budget missed subagent usage for %s: no AIMessage to charge", tool_call_id)
            continue
        updates[target] = _add_subagent_usage(updates.get(target, messages[target]), usage)
    return [updates[idx] for idx in sorted(updates)]


def _attribute_completed_subagent_usage(messages: list[Any]) -> dict[int, AIMessage | ToolMessage]:
    """Return copied dispatch/terminal message updates without current-step attribution."""
    # Annotate subagent token usage onto the AIMessage that dispatched it.
    # Terminal usage travels with the current run's ToolMessage, so provider
    # tool-call IDs reused by another run cannot overwrite attribution state.
    # Walk backward through consecutive ToolMessages before the new AIMessage
    # so that multiple concurrent task tool calls all get their subagent tokens
    # written back to the same dispatch message (merging into one update).
    state_updates: dict[int, AIMessage | ToolMessage] = {}
    if len(messages) >= 2:
        idx = len(messages) - 2
        while idx >= 0:
            tool_msg = messages[idx]
            if not isinstance(tool_msg, ToolMessage) or not tool_msg.tool_call_id:
                break

            subagent_usage = _subagent_usage_from_tool_message(tool_msg)
            if subagent_usage:
                # Search backward from the ToolMessage to find the AIMessage
                # that dispatched it.  A single model response can dispatch
                # multiple task tool calls, so we can't assume a fixed offset.
                dispatch_idx = idx - 1
                while dispatch_idx >= 0:
                    candidate = messages[dispatch_idx]
                    if isinstance(candidate, AIMessage) and _has_tool_call(candidate, tool_msg.tool_call_id):
                        # Accumulate into an existing update for the same
                        # AIMessage (multiple task calls in one response),
                        # or merge fresh from the original message.
                        existing_update = state_updates.get(dispatch_idx)
                        state_updates[dispatch_idx] = _add_subagent_usage(existing_update if isinstance(existing_update, AIMessage) else candidate, subagent_usage)
                        tool_metadata = dict(tool_msg.additional_kwargs)
                        tool_metadata[SUBAGENT_TOKEN_USAGE_ATTRIBUTED_KEY] = True
                        state_updates[idx] = tool_msg.model_copy(update={"additional_kwargs": tool_metadata})
                        break
                    dispatch_idx -= 1
            idx -= 1

    return state_updates


@dataclass(slots=True)
class _ThreadPromptCacheTotals:
    """Bounded in-memory live prompt-cache ledger for a single thread."""

    steps: int = 0
    total_input_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_output_tokens: int = 0
    cache_bust_count: int = 0
    bust_causes: dict[str, int] = field(default_factory=dict)
    last_cache_hit_rate: float | None = None
    last_prefix_preserved: bool | None = None
    last_suspected_cause: str | None = None


class PromptCacheTelemetryStore:
    """Thread-safe bounded LRU store for per-thread prompt-cache economics & prefix diffs."""

    def __init__(self, *, max_tracked_runs: int = 100) -> None:
        self._max_tracked_runs = max(1, max_tracked_runs)
        self._lock = threading.Lock()
        self._prev_prefixes: OrderedDict[tuple[str, str], list[tuple[str, str, str | None]]] = OrderedDict()
        self._latest_diffs: dict[tuple[str, str], dict[str, Any]] = {}
        self._thread_cache_totals: OrderedDict[str, _ThreadPromptCacheTotals] = OrderedDict()

    def reset(self, thread_id: str | None = None) -> None:
        with self._lock:
            if thread_id is None:
                self._prev_prefixes.clear()
                self._latest_diffs.clear()
                self._thread_cache_totals.clear()
            else:
                keys = [k for k in self._prev_prefixes if k[0] == thread_id]
                for k in keys:
                    self._prev_prefixes.pop(k, None)
                    self._latest_diffs.pop(k, None)
                self._thread_cache_totals.pop(thread_id, None)

    def record_request_prefix(self, scope: tuple[str, str], curr: list[tuple[str, str, str | None]]) -> dict[str, Any]:
        with self._lock:
            prev = self._prev_prefixes.get(scope)
            diff = _diff_prefix_snapshots(prev, curr)
            self._prev_prefixes[scope] = curr
            self._prev_prefixes.move_to_end(scope)
            self._latest_diffs[scope] = diff
            while len(self._prev_prefixes) > self._max_tracked_runs:
                evicted, _ = self._prev_prefixes.popitem(last=False)
                self._latest_diffs.pop(evicted, None)
            return diff

    def consume_latest_diff(self, scope: tuple[str, str]) -> dict[str, Any] | None:
        with self._lock:
            return self._latest_diffs.pop(scope, None)

    def record(
        self,
        thread_id: str,
        cache_metrics: dict[str, Any],
        *,
        output_tokens: int,
    ) -> None:
        with self._lock:
            totals = self._thread_cache_totals.get(thread_id)
            if totals is None:
                totals = _ThreadPromptCacheTotals()
                self._thread_cache_totals[thread_id] = totals
            else:
                self._thread_cache_totals.move_to_end(thread_id)
            while len(self._thread_cache_totals) > self._max_tracked_runs:
                self._thread_cache_totals.popitem(last=False)

            totals.steps += 1
            totals.total_input_tokens += int(cache_metrics.get("input_tokens", 0))
            totals.total_cache_read_tokens += int(cache_metrics.get("cache_read_tokens", 0))
            totals.total_output_tokens += max(0, int(output_tokens))
            totals.last_cache_hit_rate = cache_metrics.get("cache_hit_rate")
            totals.last_prefix_preserved = cache_metrics.get("prefix_preserved")
            cause = cache_metrics.get("suspected_cause")
            totals.last_suspected_cause = str(cause) if cause is not None else None
            if cache_metrics.get("cache_bust_suspected"):
                totals.cache_bust_count += 1
                cause_key = str(cause or "unattributed")
                totals.bust_causes[cause_key] = totals.bust_causes.get(cause_key, 0) + 1

    def has_thread(self, thread_id: str) -> bool:
        with self._lock:
            return thread_id in self._thread_cache_totals

    def summary(
        self,
        thread_id: str | None = None,
        *,
        input_per_million: float = 0.0,
        input_cache_hit_per_million: float = 0.0,
        output_per_million: float = 0.0,
        currency: str = "CNY",
    ) -> dict[str, Any]:
        """Return live in-memory prompt-cache economics for one thread or all tracked threads."""
        with self._lock:
            if thread_id is not None:
                bucket = self._thread_cache_totals.get(thread_id)
                buckets = [bucket] if bucket is not None else []
                tracked_threads = 1 if bucket is not None else 0
            else:
                buckets = list(self._thread_cache_totals.values())
                tracked_threads = len(buckets)

            steps = sum(b.steps for b in buckets)
            total_in = sum(b.total_input_tokens for b in buckets)
            total_hit = sum(b.total_cache_read_tokens for b in buckets)
            total_out = sum(b.total_output_tokens for b in buckets)
            bust_count = sum(b.cache_bust_count for b in buckets)
            bust_causes: dict[str, int] = {}
            for b in buckets:
                for cause_key, count in b.bust_causes.items():
                    bust_causes[cause_key] = bust_causes.get(cause_key, 0) + count
            last_bucket = buckets[-1] if buckets else None
            last_hit_rate = last_bucket.last_cache_hit_rate if last_bucket is not None else None
            last_preserved = last_bucket.last_prefix_preserved if last_bucket is not None else None
            last_cause = last_bucket.last_suspected_cause if last_bucket is not None else None

        total_miss = max(0, total_in - total_hit)
        hit_rate = round(total_hit / total_in, 4) if total_in > 0 else 0.0
        result: dict[str, Any] = {
            "scope": thread_id if thread_id is not None else "all",
            "tracked_threads": tracked_threads,
            "steps": steps,
            "total_input_tokens": total_in,
            "total_cache_read_tokens": total_hit,
            "total_cache_miss_tokens": total_miss,
            "total_output_tokens": total_out,
            "overall_cache_hit_rate": hit_rate,
            "cache_bust_count": bust_count,
            "bust_causes": dict(sorted(bust_causes.items())),
            "last_cache_hit_rate": last_hit_rate,
            "last_prefix_preserved": last_preserved,
            "last_suspected_cause": last_cause,
        }
        if input_per_million > 0.0:
            effective_cost = (total_miss * input_per_million + total_hit * input_cache_hit_per_million + total_out * output_per_million) / 1_000_000.0
            uncached_cost = (total_in * input_per_million + total_out * output_per_million) / 1_000_000.0
            result["currency"] = currency
            result["effective_cost"] = round(effective_cost, 6)
            result["uncached_baseline_cost"] = round(uncached_cost, 6)
            result["cache_savings"] = round(uncached_cost - effective_cost, 6)
        return result


_SHARED_PROMPT_CACHE_STORE_LOCK = threading.Lock()
_SHARED_PROMPT_CACHE_STORE: PromptCacheTelemetryStore | None = None


def get_shared_prompt_cache_store(*, max_tracked_runs: int = 100) -> PromptCacheTelemetryStore:
    """Return the process-wide prompt-cache telemetry store shared across Gateway runs."""
    global _SHARED_PROMPT_CACHE_STORE
    with _SHARED_PROMPT_CACHE_STORE_LOCK:
        if _SHARED_PROMPT_CACHE_STORE is None:
            _SHARED_PROMPT_CACHE_STORE = PromptCacheTelemetryStore(max_tracked_runs=max_tracked_runs)
        return _SHARED_PROMPT_CACHE_STORE


def peek_shared_prompt_cache_store() -> PromptCacheTelemetryStore | None:
    """Return the shared prompt-cache store if initialized, without allocating one."""
    with _SHARED_PROMPT_CACHE_STORE_LOCK:
        return _SHARED_PROMPT_CACHE_STORE


def reset_shared_prompt_cache_store(thread_id: str | None = None) -> None:
    """Reset one thread or all tracked threads in the shared prompt-cache store."""
    store = peek_shared_prompt_cache_store()
    if store is not None:
        store.reset(thread_id=thread_id)


class TokenUsageMiddleware(AgentMiddleware):
    """Logs token usage from model responses, tracks prefix stability, and annotates each AI step."""

    def __init__(
        self,
        *,
        max_tracked_runs: int = 100,
        store: PromptCacheTelemetryStore | None = None,
        use_shared_store: bool = False,
    ) -> None:
        super().__init__()
        self._max_tracked_runs = max(1, max_tracked_runs)
        if store is not None:
            self._store = store
        elif use_shared_store:
            self._store = get_shared_prompt_cache_store(max_tracked_runs=self._max_tracked_runs)
        else:
            self._store = PromptCacheTelemetryStore(max_tracked_runs=self._max_tracked_runs)

    @classmethod
    def from_shared_store(cls, *, max_tracked_runs: int = 100) -> TokenUsageMiddleware:
        """Create middleware backed by the process-wide prompt-cache telemetry store."""
        return cls(max_tracked_runs=max_tracked_runs, use_shared_store=True)

    @staticmethod
    def _scope_key(runtime: Runtime | None) -> tuple[str, str]:
        ctx = getattr(runtime, "context", None)
        if isinstance(ctx, dict):
            thread_id = str(ctx.get("thread_id") or "default")
            run_id = str(ctx.get("run_id") or "default")
            return thread_id, run_id
        return "default", "default"

    def reset(self, thread_id: str | None = None) -> None:
        self._store.reset(thread_id=thread_id)

    def _record_cache_telemetry(
        self,
        thread_id: str,
        cache_metrics: dict[str, Any],
        *,
        output_tokens: int,
    ) -> None:
        self._store.record(thread_id, cache_metrics, output_tokens=output_tokens)

    def get_prompt_cache_summary(
        self,
        thread_id: str | None = None,
        *,
        input_per_million: float = 0.0,
        input_cache_hit_per_million: float = 0.0,
        output_per_million: float = 0.0,
        currency: str = "CNY",
    ) -> dict[str, Any]:
        """Return live in-memory prompt-cache economics for one thread or all tracked threads."""
        return self._store.summary(
            thread_id=thread_id,
            input_per_million=input_per_million,
            input_cache_hit_per_million=input_cache_hit_per_million,
            output_per_million=output_per_million,
            currency=currency,
        )

    def _record_model_request(self, request: ModelRequest) -> None:
        scope = self._scope_key(getattr(request, "runtime", None))
        curr = _snapshot_request_prefix(request)
        self._store.record_request_prefix(scope, curr)

    def _consume_latest_diff(self, runtime: Runtime | None) -> dict[str, Any] | None:
        scope = self._scope_key(runtime)
        return self._store.consume_latest_diff(scope)

    @override
    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelCallResult:
        self._record_model_request(request)
        return handler(request)

    @override
    async def awrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]) -> ModelCallResult:
        self._record_model_request(request)
        return await handler(request)

    def _apply(self, state: AgentState, runtime: Runtime | None = None) -> dict | None:
        messages = state.get("messages", [])
        if not messages:
            return None

        state_updates = _attribute_completed_subagent_usage(messages)

        last = messages[-1]
        if not isinstance(last, AIMessage):
            if state_updates:
                return {"messages": [state_updates[idx] for idx in sorted(state_updates)]}
            return None

        usage = getattr(last, "usage_metadata", None)
        if usage:
            input_token_details = usage.get("input_token_details") or {}
            output_token_details = usage.get("output_token_details") or {}
            detail_parts = []
            if input_token_details:
                detail_parts.append(f"input_token_details={input_token_details}")
            if output_token_details:
                detail_parts.append(f"output_token_details={output_token_details}")
            detail_suffix = f" {' '.join(detail_parts)}" if detail_parts else ""
            logger.info(
                "LLM token usage: input=%s output=%s total=%s%s",
                usage.get("input_tokens", "?"),
                usage.get("output_tokens", "?"),
                usage.get("total_tokens", "?"),
                detail_suffix,
            )

        todos = state.get("todos") or []
        attribution = _build_attribution(last, todos if isinstance(todos, list) else [])
        prefix_diff = self._consume_latest_diff(runtime)
        additional_kwargs = dict(getattr(last, "additional_kwargs", {}) or {})
        existing_cache_metrics = additional_kwargs.get(PROMPT_CACHE_METRICS_KEY)
        if isinstance(existing_cache_metrics, dict) and prefix_diff is None:
            cache_metrics = existing_cache_metrics
        else:
            cache_metrics = _build_prompt_cache_metrics(messages, last, prefix_diff=prefix_diff)

        attribution_same = additional_kwargs.get(TOKEN_USAGE_ATTRIBUTION_KEY) == attribution
        cache_same = (cache_metrics is None) or (additional_kwargs.get(PROMPT_CACHE_METRICS_KEY) == cache_metrics)
        if attribution_same and cache_same:
            return {"messages": [state_updates[idx] for idx in sorted(state_updates)]} if state_updates else None

        additional_kwargs[TOKEN_USAGE_ATTRIBUTION_KEY] = attribution
        if cache_metrics is not None:
            additional_kwargs[PROMPT_CACHE_METRICS_KEY] = cache_metrics
            if not cache_same:
                thread_id, _ = self._scope_key(runtime)
                out_tokens = int(usage.get("output_tokens", 0)) if isinstance(usage, dict) else 0
                self._record_cache_telemetry(thread_id, cache_metrics, output_tokens=out_tokens)
            if cache_metrics["cache_bust_suspected"]:
                logger.warning(
                    "Prompt cache bust suspected: hit_rate dropped from %.1f%% to %.1f%% (input=%d, cache_read=%d, cause=%s, diverged_idx=%s)",
                    (cache_metrics["previous_cache_hit_rate"] or 0.0) * 100.0,
                    cache_metrics["cache_hit_rate"] * 100.0,
                    cache_metrics["input_tokens"],
                    cache_metrics["cache_read_tokens"],
                    cache_metrics.get("suspected_cause"),
                    cache_metrics.get("first_diverged_index"),
                )
        updated_msg = last.model_copy(update={"additional_kwargs": additional_kwargs})
        state_updates[len(messages) - 1] = updated_msg
        return {"messages": [state_updates[idx] for idx in sorted(state_updates)]}

    @override
    def after_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        return self._apply(state, runtime)

    @override
    async def aafter_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        return self._apply(state, runtime)


class CompletedSubagentUsageMiddleware(AgentMiddleware):
    """Backfill completed subagent usage before the lead budget checks it."""

    def _apply(self, state: AgentState) -> dict | None:
        state_updates = _attribute_completed_subagent_usage(state.get("messages", []))
        return {"messages": [state_updates[idx] for idx in sorted(state_updates)]} if state_updates else None

    @override
    def after_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        return self._apply(state)

    @override
    async def aafter_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        return self._apply(state)
