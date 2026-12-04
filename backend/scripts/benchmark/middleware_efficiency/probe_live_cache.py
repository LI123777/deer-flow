"""Minimal live Qwen (DashScope) / OpenAI-compatible prompt-cache probe.

Verifies `cache_read` / `cached_tokens` telemetry and empirically reproduces
Turn-4 cache-busting when a historical ToolMessage is mutated in place.

Run from `backend/`:
    python .venv/Scripts/venv_python.py --chdir-backend -m scripts.benchmark.middleware_efficiency.probe_live_cache --model qwen-plus
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from deerflow.agents.lead_agent.agent import build_middlewares
from deerflow.config.app_config import AppConfig
from deerflow.models.factory import create_chat_model

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_CONFIG = _REPO_ROOT / "config.yaml"
_DEFAULT_ENV = _REPO_ROOT / ".env"


def _compute_cost_cny(
    input_tokens: int,
    cache_read: int,
    output_tokens: int,
    pricing: dict[str, Any] | None,
) -> float:
    p = pricing or {}
    in_miss_rate = float(p.get("input_per_million", 0.8))
    in_hit_rate = float(p.get("input_cache_hit_per_million", in_miss_rate))
    out_rate = float(p.get("output_per_million", 2.0))
    miss_tokens = max(0, input_tokens - cache_read)
    return (miss_tokens * in_miss_rate + cache_read * in_hit_rate + output_tokens * out_rate) / 1_000_000.0


def _extract_usage(resp: AIMessage, pricing: dict[str, Any] | None) -> dict[str, Any]:
    usage = getattr(resp, "usage_metadata", None) or {}
    in_tok = int(usage.get("input_tokens", 0) or 0)
    out_tok = int(usage.get("output_tokens", 0) or 0)
    details = usage.get("input_token_details") or {}
    cache_read = int(details.get("cache_read", 0) or 0)

    # Fallback: some OpenAI-compatible gateways report cached_tokens under response_metadata.token_usage
    if cache_read == 0:
        resp_meta = getattr(resp, "response_metadata", None) or {}
        tok_usage = resp_meta.get("token_usage") or {}
        ptd = tok_usage.get("prompt_tokens_details") or {}
        raw_cached = ptd.get("cached_tokens") or tok_usage.get("cached_tokens") or tok_usage.get("prompt_cache_hit_tokens")
        if isinstance(raw_cached, int) and raw_cached > 0:
            cache_read = raw_cached

    hit_rate = (cache_read / in_tok) if in_tok > 0 else 0.0
    cost = _compute_cost_cny(in_tok, cache_read, out_tok, pricing)
    return {
        "input_tokens": in_tok,
        "cache_read": cache_read,
        "cache_miss": max(0, in_tok - cache_read),
        "cache_hit_rate": round(hit_rate, 4),
        "output_tokens": out_tok,
        "effective_cost_cny": round(cost, 6),
    }


def _build_static_system_prompt(run_nonce: str) -> str:
    """Create a ~2,000-token static system prompt (> Qwen 1,024-token cache minimum)."""
    paragraphs = [
        f"You are a concise software architecture analyst (probe session {run_nonce}). Always reply in at most 15 words.",
        "Guidelines for middleware analysis: inspect ordering invariants, tool result metadata, checkpoint durability, prompt-cache prefix stability, and failure classification.",
    ]
    filler = (
        "Middleware execution contract: before_agent runs 0..N, wrap_model_call nests outermost 0..N, "
        "after_model runs N..0, and wrap_tool_call intercepts execution while preserving raw tool receipts "
        "and deterministic transform trails in additional_kwargs. "
    )
    paragraphs.extend([f"[Policy section {i:02d}] {filler}" for i in range(1, 46)])
    return "\n".join(paragraphs)


def _build_synthetic_tool_output() -> str:
    """Create a ~1,200-token deterministic synthetic tool output payload."""
    lines = [f"entry_{i:03d}: module=deerflow.agents.middlewares.layer_{i % 7} status=ok latency_ms={12 + (i * 7) % 90} tokens={240 + i * 3} note='verified prefix stability across turn boundary {i}'" for i in range(1, 70)]
    return "\n".join(lines)


def run_probe(*, model_name: str | None = None) -> dict[str, Any]:
    if _DEFAULT_ENV.is_file():
        load_dotenv(_DEFAULT_ENV, override=False)

    cfg = AppConfig.from_file(_DEFAULT_CONFIG)
    resolved_model = model_name or (cfg.models[0].name if cfg.models else "qwen-plus")
    model_cfg = cfg.get_model_config(resolved_model)
    if model_cfg is None:
        raise RuntimeError(f"Model '{resolved_model}' not found in {_DEFAULT_CONFIG}")

    # Verify credential presence without inspecting secret values
    if "qwen" in resolved_model.lower() and not os.environ.get("DASHSCOPE_API_KEY"):
        raise RuntimeError("DASHSCOPE_API_KEY is not set. Please fill it in deer-flow/.env before running the live probe.")

    mws = build_middlewares(
        {"configurable": {"thread_id": "live-cache-probe", "subagent_enabled": True}},
        model_name=resolved_model,
        app_config=cfg,
    )
    mw_names = [type(m).__name__ for m in mws]
    has_summarization = any("Summarization" in name for name in mw_names)

    pricing = model_cfg.pricing
    model = create_chat_model(
        name=resolved_model,
        thinking_enabled=False,
        max_tokens=64,
        app_config=cfg,
        attach_tracing=False,
    )

    run_nonce = f"probe-{int(time.time())}"
    sys_msg = SystemMessage(content=_build_static_system_prompt(run_nonce))
    large_tool_text = _build_synthetic_tool_output()

    # Turn 1: Cold prefill (System + User1)
    msgs_t1 = [sys_msg, HumanMessage(content="Acknowledge readiness in 5 words.")]
    t0 = time.perf_counter()
    r1 = model.invoke(msgs_t1)
    dt1 = round(time.perf_counter() - t0, 3)
    u1 = _extract_usage(r1, pricing)

    # Turn 2: Append-only with a large tool exchange (Prefix 100% preserved)
    ai_tool_call = AIMessage(
        content="",
        tool_calls=[{"id": "call_probe_1", "name": "read_file", "args": {"path": "/mnt/user-data/workspace/report.log"}}],
    )
    tool_msg_full = ToolMessage(
        content=large_tool_text,
        tool_call_id="call_probe_1",
        name="read_file",
    )
    msgs_t2 = [
        *msgs_t1,
        AIMessage(content=str(r1.content or "Ready.")),
        HumanMessage(content="Inspect report.log and confirm line count."),
        ai_tool_call,
        tool_msg_full,
        HumanMessage(content="Summarize entry_001 and entry_069 in 10 words."),
    ]
    t0 = time.perf_counter()
    r2 = model.invoke(msgs_t2)
    dt2 = round(time.perf_counter() - t0, 3)
    u2 = _extract_usage(r2, pricing)

    # Turn 3: Append-only continuation (System + Tool output BOTH cached now!)
    msgs_t3 = [
        *msgs_t2,
        AIMessage(content=str(r2.content or "Checked.")),
        HumanMessage(content="Now confirm entry_020 latency in 8 words."),
    ]
    t0 = time.perf_counter()
    r3 = model.invoke(msgs_t3)
    dt3 = round(time.perf_counter() - t0, 3)
    u3 = _extract_usage(r3, pricing)

    # Turn 4: Naive mid-history pruning (mutates tool_msg_full in place -> busts suffix cache!)
    tool_msg_pruned = ToolMessage(
        content=large_tool_text[:280] + "\n[... middle 80% omitted by naive pruning ...]\n" + large_tool_text[-280:],
        tool_call_id="call_probe_1",
        name="read_file",
    )
    msgs_t4 = [
        *msgs_t1,
        AIMessage(content=str(r1.content or "Ready.")),
        HumanMessage(content="Inspect report.log and confirm line count."),
        ai_tool_call,
        tool_msg_pruned,
        HumanMessage(content="Summarize entry_001 and entry_069 in 10 words."),
        AIMessage(content=str(r2.content or "Checked.")),
        HumanMessage(content="Now confirm entry_020 latency in 8 words."),
        AIMessage(content=str(r3.content or "Noted.")),
        HumanMessage(content="Give a 6-word final confirmation."),
    ]
    t0 = time.perf_counter()
    r4 = model.invoke(msgs_t4)
    dt4 = round(time.perf_counter() - t0, 3)
    u4 = _extract_usage(r4, pricing)

    turns = [
        {"turn": 1, "scenario": "cold_prefill", "latency_s": dt1, **u1},
        {"turn": 2, "scenario": "append_with_large_tool", "latency_s": dt2, **u2},
        {"turn": 3, "scenario": "append_prefix_preserved", "latency_s": dt3, **u3},
        {"turn": 4, "scenario": "naive_mid_history_prune_cache_bust", "latency_s": dt4, **u4},
    ]
    total_cost = round(sum(t["effective_cost_cny"] for t in turns), 6)

    return {
        "model": resolved_model,
        "middleware_count": len(mw_names),
        "summarization_active": has_summarization,
        "turns": turns,
        "total_probe_cost_cny": total_cost,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run live prompt-cache probe against configured Qwen/OpenAI-compatible model.")
    parser.add_argument("--model", default=None, help="Model name from config.yaml (default: first model, e.g. qwen-plus).")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to write JSON probe output.")
    args = parser.parse_args(argv)

    report = run_probe(model_name=args.model)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
