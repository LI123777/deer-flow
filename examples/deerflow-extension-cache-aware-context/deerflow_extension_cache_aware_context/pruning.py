"""Prompt-cache-aware, epoch-batched read-only tool-result pruning middleware.

Zero imports from DeerFlow host internals — relies exclusively on public
LangChain/LangGraph message contracts and ``deerflow-extension-api``.

Why epoch-batched pruning beats naive per-turn pruning:
  Every in-place edit to a historical message invalidates the provider's KV
  prefix cache from the earliest mutated message onward. Shortening one old
  tool result per turn causes repeated cache busts: raw input tokens drop, but
  effective billed cost rises because cached hits (10-20% price) collapse into
  full-price cache misses (100% price).

  This middleware computes the exact prefix-cache amortization ROI over a
  configurable horizon H and cache-hit discount ratio alpha:

      net_roi = (H + 1) * alpha * delta_tokens - (1 - alpha) * suffix_after_tokens

  It keeps the prompt prefix 100% frozen between epochs and executes ONE batched
  compaction only when amortized future cache savings outweigh the one-time
  cache-rebuild penalty (or when total context approaches ``force_prune_tokens``).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass
from typing import Any, NotRequired, override

from deerflow_extension_api.tool_transform import append_tool_transform
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.runtime import Runtime
from pydantic import BaseModel, ConfigDict, Field

MARKER = "cache_aware_shortened"
ORIGINAL_CHARS_KEY = "cache_aware_original_chars"
ORIGINAL_SHA256_KEY = "cache_aware_original_sha256"
EPOCH_KEY = "cache_aware_epoch"
STATE_KEY = "cache_aware_compaction"

READ_TOOLS = frozenset({"read_file", "read_file_tool", "grep", "glob", "ls", "web_fetch", "web_search"})
logger = logging.getLogger(__name__)


class CacheAwareOptions(BaseModel):
    """Strict, JSON-safe configuration for cache-aware epoch pruning."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True)

    enabled: bool = False
    trigger_tokens: int = Field(default=12000, ge=500, le=2_000_000)
    force_prune_tokens: int = Field(default=64000, ge=1000, le=2_000_000)
    preserve_recent_messages: int = Field(default=4, ge=2, le=100)
    min_result_chars: int = Field(default=2000, ge=400, le=1_000_000)
    edge_chars: int = Field(default=240, ge=64, le=4000)
    min_calls_between_epochs: int = Field(default=6, ge=1, le=1000)
    max_pruned_per_epoch: int = Field(default=16, ge=1, le=128)
    cache_hit_discount_ratio: float = Field(default=0.2, gt=0.0, lt=1.0)
    amortization_horizon_turns: int = Field(default=6, ge=1, le=100)
    min_net_roi_tokens: int = Field(default=256, ge=0, le=1_000_000)
    adaptive_stickiness: bool = False
    adaptive_min_observations: int = Field(default=3, ge=1, le=50)


class CacheAwareState(AgentState):
    cache_aware_compaction: NotRequired[dict[str, Any]]


@dataclass(frozen=True)
class Candidate:
    index: int
    message: ToolMessage
    tool_name: str
    original_tokens: int
    compacted_content: str
    compacted_tokens: int
    original_sha256: str

    @property
    def saved_tokens(self) -> int:
        return max(0, self.original_tokens - self.compacted_tokens)


@dataclass(frozen=True)
class EpochPlan:
    candidates: tuple[Candidate, ...]
    earliest_index: int
    delta_tokens: int
    suffix_after_tokens: int
    net_roi_tokens: float
    forced: bool
    observed_p_hit: float | None = None
    effective_alpha: float = 0.2


def _estimate_tokens(msg: BaseMessage) -> int:
    content = msg.content
    if isinstance(content, str):
        return max(8, len(content) // 4 + 4)
    try:
        rendered = json.dumps(content, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        rendered = str(content)
    return max(8, len(rendered) // 4 + 4)


def _compact_tool_text(content: str, *, tool_name: str, edge_chars: int, digest: str) -> str:
    omitted = max(0, len(content) - edge_chars * 2)
    notice = f"\n[cache-aware epoch prune: {tool_name} output shortened from {len(content)} chars ({omitted} chars omitted; sha256={digest[:12]}; re-read if full text needed)]\n"
    return f"{content[:edge_chars]}{notice}{content[-edge_chars:]}"


def find_eligible_candidates(messages: list[BaseMessage], options: CacheAwareOptions) -> list[Candidate]:
    """Identify safe, unambiguous historical read-only ToolMessages eligible for batch pruning."""
    calls: dict[str, tuple[int, dict[str, Any]]] = {}
    call_counts: Counter[str] = Counter()
    result_counts: Counter[str] = Counter(m.tool_call_id for m in messages if isinstance(m, ToolMessage) and m.tool_call_id)
    msg_ids: Counter[str] = Counter(m.id for m in messages if getattr(m, "id", None))

    for idx, msg in enumerate(messages):
        if isinstance(msg, AIMessage):
            for call in msg.tool_calls or ():
                cid = call.get("id")
                if isinstance(cid, str) and cid:
                    call_counts[cid] += 1
                    calls[cid] = (idx, call)

    boundary = len(messages) - options.preserve_recent_messages
    eligible: list[Candidate] = []
    for idx, msg in enumerate(messages):
        if idx >= boundary or not isinstance(msg, ToolMessage):
            continue
        if not msg.id or msg_ids[msg.id] != 1:
            continue
        pair = calls.get(msg.tool_call_id)
        if not pair or call_counts[msg.tool_call_id] != 1 or result_counts[msg.tool_call_id] != 1:
            continue
        call_idx, call = pair
        tool_name = str(call.get("name") or msg.name or "")
        if not (0 <= call_idx < idx < boundary) or tool_name not in READ_TOOLS:
            continue
        kwargs = msg.additional_kwargs if isinstance(msg.additional_kwargs, dict) else {}
        if msg.status != "success" or kwargs.get(MARKER):
            continue
        if "deerflow_tool_meta" in kwargs:
            meta = kwargs["deerflow_tool_meta"]
            if not isinstance(meta, dict) or meta.get("status") != "success":
                continue
        if not isinstance(msg.content, str) or len(msg.content) < options.min_result_chars:
            continue
        lowered_head = msg.content.lstrip()[:32].lower()
        if lowered_head.startswith(("error:", "error ", "traceback")):
            continue
        args_blob = json.dumps(call.get("args", {}), ensure_ascii=False, default=str).lower()
        if "skill.md" in args_blob or "/skills/" in args_blob or "/.skills/" in args_blob:
            continue

        digest = hashlib.sha256(msg.content.encode("utf-8")).hexdigest()
        compacted = _compact_tool_text(msg.content, tool_name=tool_name, edge_chars=options.edge_chars, digest=digest)
        orig_tok = _estimate_tokens(msg)
        comp_tok = max(8, len(compacted) // 4 + 4)
        if orig_tok - comp_tok <= 0:
            continue
        eligible.append(
            Candidate(
                index=idx,
                message=msg,
                tool_name=tool_name,
                original_tokens=orig_tok,
                compacted_content=compacted,
                compacted_tokens=comp_tok,
                original_sha256=digest,
            )
        )
    return eligible


def _extract_cache_read_tokens(msg: AIMessage) -> int:
    usage = getattr(msg, "usage_metadata", None) or {}
    details = usage.get("input_token_details") or {}
    raw = details.get("cache_read")
    if isinstance(raw, int) and raw > 0:
        return raw
    resp_meta = getattr(msg, "response_metadata", None) or {}
    tok_usage = resp_meta.get("token_usage") or {}
    ptd = tok_usage.get("prompt_tokens_details") or {}
    for candidate in (ptd.get("cached_tokens"), tok_usage.get("cached_tokens"), tok_usage.get("prompt_cache_hit_tokens")):
        if isinstance(candidate, int) and candidate > 0:
            return candidate
    return 0


def estimate_observed_hit_probability(
    messages: list[BaseMessage],
    *,
    min_observations: int = 3,
    min_input_tokens: int = 1024,
    window: int = 6,
) -> float | None:
    """Estimate warm-turn KV prefix cache hit probability ``p_hit`` from prior AIMessage usage.

    Skips the first qualifying turn (always cold prefill) so ``p_hit`` reflects
    steady-state provider stickiness rather than cold-start bias.
    """
    rates: list[float] = []
    seen_cold = False
    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        usage = getattr(msg, "usage_metadata", None)
        if not isinstance(usage, dict):
            continue
        in_tok = int(usage.get("input_tokens", 0) or 0)
        if in_tok < min_input_tokens:
            continue
        if not seen_cold:
            seen_cold = True
            continue
        cache_read = min(in_tok, _extract_cache_read_tokens(msg))
        rates.append(cache_read / in_tok)

    if len(rates) < min_observations:
        return None
    recent = rates[-window:]
    return round(sum(recent) / len(recent), 4)


def plan_epoch_compaction(messages: list[BaseMessage], options: CacheAwareOptions) -> EpochPlan | None:
    """Choose the suffix-aligned batch of candidates maximizing amortized cache-aware ROI."""
    total_tokens = sum(_estimate_tokens(m) for m in messages)
    forced = total_tokens >= options.force_prune_tokens
    if not forced and total_tokens < options.trigger_tokens:
        return None

    eligible = find_eligible_candidates(messages, options)
    if not eligible:
        return None

    # Precompute suffix token sums so any cut index evaluates in O(1).
    msg_tokens = [_estimate_tokens(m) for m in messages]
    suffix_sums = [0] * (len(messages) + 1)
    for i in range(len(messages) - 1, -1, -1):
        suffix_sums[i] = suffix_sums[i + 1] + msg_tokens[i]

    list_alpha = options.cache_hit_discount_ratio
    observed_p_hit: float | None = None
    alpha = list_alpha
    if options.adaptive_stickiness:
        observed_p_hit = estimate_observed_hit_probability(
            messages,
            min_observations=options.adaptive_min_observations,
        )
        if observed_p_hit is not None:
            # Effective token cost ratio incorporating runtime provider stickiness:
            # sticky providers (p_hit ~ 1.0) -> alpha_eff ~ list_alpha;
            # load-balanced non-sticky replicas (p_hit << 1.0) -> higher alpha_eff, lower rebuild tax.
            alpha = max(list_alpha, min(0.99, 1.0 - observed_p_hit * (1.0 - list_alpha)))
    horizon = options.amortization_horizon_turns

    best_plan: EpochPlan | None = None
    for start in range(len(eligible)):
        batch = tuple(eligible[start : start + options.max_pruned_per_epoch])
        earliest_idx = batch[0].index
        delta_tokens = sum(c.saved_tokens for c in batch)
        suffix_before = suffix_sums[earliest_idx]
        suffix_after = max(0, suffix_before - delta_tokens)
        # Positive when H future cached turns save more than the one-time rebuild penalty.
        net_roi = (horizon + 1) * alpha * delta_tokens - (1.0 - alpha) * suffix_after

        if not forced and net_roi < options.min_net_roi_tokens:
            continue

        candidate_plan = EpochPlan(
            candidates=batch,
            earliest_index=earliest_idx,
            delta_tokens=delta_tokens,
            suffix_after_tokens=suffix_after,
            net_roi_tokens=round(net_roi, 2),
            forced=forced,
            observed_p_hit=observed_p_hit,
            effective_alpha=round(alpha, 4),
        )
        if best_plan is None:
            best_plan = candidate_plan
        elif forced:
            if candidate_plan.delta_tokens > best_plan.delta_tokens:
                best_plan = candidate_plan
        elif candidate_plan.net_roi_tokens > best_plan.net_roi_tokens:
            best_plan = candidate_plan

    return best_plan


class CacheAwareContextMiddleware(AgentMiddleware[CacheAwareState]):
    """Epoch-batched read-only tool-result pruning middleware preserving KV prefix cache."""

    state_schema = CacheAwareState

    def __init__(self, options: CacheAwareOptions) -> None:
        super().__init__()
        self._options = options

    def release_policy_parameters(self) -> dict[str, object]:
        return {
            "policy": "epoch_amortized_prefix_cache_v1",
            **self._options.model_dump(mode="python"),
        }

    def _run_step(self, state: CacheAwareState) -> dict[str, Any] | None:
        if not self._options.enabled:
            return None

        messages = list(state.get("messages") or [])
        if len(messages) <= self._options.preserve_recent_messages + 2:
            return None

        meta = dict(state.get(STATE_KEY) or {})
        calls_seen = int(meta.get("calls_seen", 0)) + 1
        last_epoch_call = meta.get("last_epoch_call")
        epochs_executed = int(meta.get("epochs_executed", 0))

        # Respect epoch cooldown unless approaching force_prune_tokens ceiling.
        total_tokens = sum(_estimate_tokens(m) for m in messages)
        in_cooldown = isinstance(last_epoch_call, int) and (calls_seen - last_epoch_call) < self._options.min_calls_between_epochs and total_tokens < self._options.force_prune_tokens
        if in_cooldown:
            meta["calls_seen"] = calls_seen
            return {STATE_KEY: meta}

        plan = plan_epoch_compaction(messages, self._options)
        if plan is None:
            meta["calls_seen"] = calls_seen
            return {STATE_KEY: meta}

        next_epoch = epochs_executed + 1
        replacements: list[ToolMessage] = []
        for cand in plan.candidates:
            updated_kwargs = dict(cand.message.additional_kwargs or {})
            updated_kwargs[MARKER] = True
            updated_kwargs[ORIGINAL_CHARS_KEY] = len(str(cand.message.content))
            updated_kwargs[ORIGINAL_SHA256_KEY] = cand.original_sha256
            updated_kwargs[EPOCH_KEY] = next_epoch
            # The host's transform trail is the only place observers learn that a
            # tool result no longer holds the bytes the tool returned. Without
            # this entry the UI and receipt verification would read the
            # placeholder as the original output.
            append_tool_transform(
                updated_kwargs,
                "cache_aware_epoch_compacted",
                by="CacheAwareContextMiddleware",
                source_sha256=cand.original_sha256,
            )
            replacements.append(
                cand.message.model_copy(
                    update={
                        "content": cand.compacted_content,
                        "additional_kwargs": updated_kwargs,
                    }
                )
            )

        logger.info(
            "Cache-aware epoch %d compacted %d tool results (delta_tokens=%d, suffix_after=%d, net_roi=%.1f, alpha_eff=%.3f, p_hit=%s, forced=%s)",
            next_epoch,
            len(replacements),
            plan.delta_tokens,
            plan.suffix_after_tokens,
            plan.net_roi_tokens,
            plan.effective_alpha,
            plan.observed_p_hit,
            plan.forced,
        )
        meta.update(
            {
                "calls_seen": calls_seen,
                "last_epoch_call": calls_seen,
                "epochs_executed": next_epoch,
                "total_pruned_messages": int(meta.get("total_pruned_messages", 0)) + len(replacements),
                "total_saved_tokens_est": int(meta.get("total_saved_tokens_est", 0)) + plan.delta_tokens,
                "last_plan_net_roi_tokens": plan.net_roi_tokens,
                "last_plan_observed_p_hit": plan.observed_p_hit,
                "last_plan_effective_alpha": plan.effective_alpha,
            }
        )
        return {"messages": replacements, STATE_KEY: meta}

    @override
    def before_model(self, state: CacheAwareState, runtime: Runtime) -> dict[str, Any] | None:
        return self._run_step(state)

    @override
    async def abefore_model(self, state: CacheAwareState, runtime: Runtime) -> dict[str, Any] | None:
        return self._run_step(state)
