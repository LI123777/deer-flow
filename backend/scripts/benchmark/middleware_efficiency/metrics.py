"""Shared prompt-cache economics, prefix-bust detection, and pricing metrics."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage


@dataclass(frozen=True)
class PricingSpec:
    """Per-million token pricing (defaults match DeepSeek official CNY rates)."""

    currency: str = "CNY"
    input_per_million: float = 2.0
    input_cache_hit_per_million: float = 0.2
    output_per_million: float = 3.0

    @property
    def cache_hit_discount_ratio(self) -> float:
        if self.input_per_million <= 0:
            return 0.2
        ratio = self.input_cache_hit_per_million / self.input_per_million
        return max(0.01, min(0.99, ratio))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> PricingSpec:
        if not raw:
            return cls()
        miss = float(raw.get("input_per_million", 2.0))
        hit = float(raw.get("input_cache_hit_per_million", miss))
        out = float(raw.get("output_per_million", 3.0))
        return cls(
            currency=str(raw.get("currency", "CNY")),
            input_per_million=miss,
            input_cache_hit_per_million=hit,
            output_per_million=out,
        )


PRICING_PRESETS: dict[str, PricingSpec] = {
    "deepseek": PricingSpec(
        currency="CNY",
        input_per_million=2.0,
        input_cache_hit_per_million=0.2,
        output_per_million=3.0,
    ),
    "qwen": PricingSpec(
        currency="CNY",
        input_per_million=0.8,
        input_cache_hit_per_million=0.16,
        output_per_million=2.0,
    ),
}


def compute_effective_cost(
    *,
    input_tokens: int,
    cache_read_tokens: int,
    output_tokens: int,
    pricing: PricingSpec | None = None,
) -> float:
    """Compute effective billed cost accounting for cache-hit discount."""
    spec = pricing or PricingSpec()
    clamped_hit = max(0, min(cache_read_tokens, input_tokens))
    miss_tokens = max(0, input_tokens - clamped_hit)
    return (miss_tokens * spec.input_per_million + clamped_hit * spec.input_cache_hit_per_million + max(0, output_tokens) * spec.output_per_million) / 1_000_000.0


def _canonical_message_payload(msg: BaseMessage) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": msg.type,
        "content": msg.content,
    }
    if isinstance(msg, AIMessage) and msg.tool_calls:
        payload["tool_calls"] = [{"id": tc.get("id"), "name": tc.get("name"), "args": tc.get("args")} for tc in msg.tool_calls]
    if isinstance(msg, ToolMessage):
        payload["tool_call_id"] = msg.tool_call_id
        payload["name"] = msg.name
    return payload


def message_prefix_fingerprint(msg: BaseMessage) -> str:
    """Return a stable SHA-256 digest of a model-visible message."""
    blob = json.dumps(_canonical_message_payload(msg), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def estimate_message_tokens(msg: BaseMessage) -> int:
    """Deterministic lightweight token estimator (~4 chars/token + message overhead)."""
    blob = json.dumps(_canonical_message_payload(msg), sort_keys=True, ensure_ascii=False, default=str)
    return max(8, len(blob) // 4 + 4)


@dataclass(frozen=True)
class TurnCacheMetrics:
    turn: int
    input_tokens: int
    cache_read_tokens: int
    cache_miss_tokens: int
    output_tokens: int
    cache_hit_rate: float
    effective_cost: float
    cache_bust: bool
    first_diverged_index: int | None
    preserved_prefix_messages: int


@dataclass(frozen=True)
class RunCacheSummary:
    turns: int
    total_input_tokens: int
    total_cache_read_tokens: int
    total_cache_miss_tokens: int
    total_output_tokens: int
    overall_cache_hit_rate: float
    total_effective_cost: float
    currency: str
    cache_bust_count: int
    cache_bust_turns: list[int]
    per_turn: list[dict[str, Any]]


class DeepSeekPrefixCacheSimulator:
    """Deterministic simulator of DeepSeek's 64-token block KV prefix cache.

    DeepSeek caches prompt prefixes in 64-token blocks starting from token 0.
    If turn *t* preserves the exact first *k* messages of turn *t-1* (or any
    prior warm prefix in the same session), all full 64-token blocks inside
    that matching prefix are billed at the cache-hit rate. If an earlier
    message at index *d < len(prev)* is mutated, all blocks from index *d*
    onward miss the cache (a *cache bust*).
    """

    def __init__(
        self,
        *,
        pricing: PricingSpec | None = None,
        block_size_tokens: int = 64,
        default_output_tokens: int = 120,
    ) -> None:
        self._pricing = pricing or PricingSpec()
        self._block_size = max(1, block_size_tokens)
        self._default_output_tokens = default_output_tokens

    def evaluate_trace(
        self,
        seen_message_lists: Sequence[Sequence[BaseMessage]],
        output_tokens_per_turn: Sequence[int] | None = None,
    ) -> RunCacheSummary:
        prev_fps: list[str] = []
        per_turn: list[TurnCacheMetrics] = []

        for idx, msgs in enumerate(seen_message_lists, start=1):
            fps = [message_prefix_fingerprint(m) for m in msgs]
            toks = [estimate_message_tokens(m) for m in msgs]
            total_in = sum(toks)
            out_tok = int(output_tokens_per_turn[idx - 1]) if output_tokens_per_turn is not None and idx - 1 < len(output_tokens_per_turn) else self._default_output_tokens

            common_count = 0
            for a, b in zip(prev_fps, fps, strict=False):
                if a == b:
                    common_count += 1
                else:
                    break

            # A cache bust occurs when an existing message from the previous turn
            # (excluding only a newly appended tail) was mutated or removed.
            # Specifically: prev had N messages, and divergence happened at index < N.
            cache_bust = bool(prev_fps) and common_count < len(prev_fps)
            first_diverged = common_count if cache_bust else None

            matched_tokens = sum(toks[:common_count])
            cache_read = (matched_tokens // self._block_size) * self._block_size
            cache_miss = max(0, total_in - cache_read)
            hit_rate = (cache_read / total_in) if total_in > 0 else 0.0
            cost = compute_effective_cost(
                input_tokens=total_in,
                cache_read_tokens=cache_read,
                output_tokens=out_tok,
                pricing=self._pricing,
            )

            per_turn.append(
                TurnCacheMetrics(
                    turn=idx,
                    input_tokens=total_in,
                    cache_read_tokens=cache_read,
                    cache_miss_tokens=cache_miss,
                    output_tokens=out_tok,
                    cache_hit_rate=round(hit_rate, 4),
                    effective_cost=round(cost, 6),
                    cache_bust=cache_bust,
                    first_diverged_index=first_diverged,
                    preserved_prefix_messages=common_count,
                )
            )
            prev_fps = fps

        total_in = sum(t.input_tokens for t in per_turn)
        total_hit = sum(t.cache_read_tokens for t in per_turn)
        total_miss = sum(t.cache_miss_tokens for t in per_turn)
        total_out = sum(t.output_tokens for t in per_turn)
        total_cost = sum(t.effective_cost for t in per_turn)
        bust_turns = [t.turn for t in per_turn if t.cache_bust]

        return RunCacheSummary(
            turns=len(per_turn),
            total_input_tokens=total_in,
            total_cache_read_tokens=total_hit,
            total_cache_miss_tokens=total_miss,
            total_output_tokens=total_out,
            overall_cache_hit_rate=round((total_hit / total_in) if total_in > 0 else 0.0, 4),
            total_effective_cost=round(total_cost, 6),
            currency=self._pricing.currency,
            cache_bust_count=len(bust_turns),
            cache_bust_turns=bust_turns,
            per_turn=[asdict(t) for t in per_turn],
        )


def extract_live_usage_summary(
    ai_messages: Sequence[AIMessage],
    *,
    pricing: PricingSpec | None = None,
) -> dict[str, Any]:
    """Aggregate real provider usage_metadata (including DeepSeek `cache_read`)."""
    spec = pricing or PricingSpec()
    per_turn: list[dict[str, Any]] = []
    for idx, msg in enumerate(ai_messages, start=1):
        usage = getattr(msg, "usage_metadata", None) or {}
        in_tok = int(usage.get("input_tokens", 0) or 0)
        out_tok = int(usage.get("output_tokens", 0) or 0)
        details = usage.get("input_token_details") or {}
        cache_read = int(details.get("cache_read", 0) or 0)
        cache_miss = max(0, in_tok - cache_read)
        hit_rate = (cache_read / in_tok) if in_tok > 0 else 0.0
        cost = compute_effective_cost(
            input_tokens=in_tok,
            cache_read_tokens=cache_read,
            output_tokens=out_tok,
            pricing=spec,
        )
        per_turn.append(
            {
                "turn": idx,
                "input_tokens": in_tok,
                "cache_read_tokens": cache_read,
                "cache_miss_tokens": cache_miss,
                "output_tokens": out_tok,
                "cache_hit_rate": round(hit_rate, 4),
                "effective_cost": round(cost, 6),
            }
        )

    total_in = sum(t["input_tokens"] for t in per_turn)
    total_hit = sum(t["cache_read_tokens"] for t in per_turn)
    total_out = sum(t["output_tokens"] for t in per_turn)
    total_cost = sum(t["effective_cost"] for t in per_turn)
    return {
        "turns": len(per_turn),
        "total_input_tokens": total_in,
        "total_cache_read_tokens": total_hit,
        "total_cache_miss_tokens": max(0, total_in - total_hit),
        "total_output_tokens": total_out,
        "overall_cache_hit_rate": round((total_hit / total_in) if total_in > 0 else 0.0, 4),
        "total_effective_cost": round(total_cost, 6),
        "currency": spec.currency,
        "per_turn": per_turn,
    }
