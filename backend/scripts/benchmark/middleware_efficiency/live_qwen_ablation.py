"""Live Qwen (DashScope) 3-arm multi-turn ablation for Module B1.

Runs the exact same 7-turn tool-rich conversation through real `qwen-plus` under
3 controlled prefix-management arms:
  1. `vanilla_baseline`: append-only (prefix 100% preserved)
  2. `naive_per_turn_prune`: shortens old read_file outputs every turn (busts KV cache every turn)
  3. `cache_aware_epoch`: our B1 `CacheAwareContextMiddleware` (one epoch-aligned batch prune,
     then frozen prefix across the remaining turns)

Uses real provider `usage_metadata["input_token_details"]["cache_read"]` / `cached_tokens`
and real wall-clock latency. Total API cost for all 3 arms combined is ~¥0.05-0.12 CNY.

Run from `backend/`:
    python .venv/Scripts/venv_python.py --chdir-backend -m scripts.benchmark.middleware_efficiency.live_qwen_ablation --model qwen-plus
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from deerflow.config.app_config import AppConfig
from deerflow.models.factory import create_chat_model

from .metrics import PricingSpec, compute_effective_cost

_REPO_ROOT = Path(__file__).resolve().parents[4]
_EXT_ROOT = _REPO_ROOT / "examples" / "deerflow-extension-cache-aware-context"
if str(_EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXT_ROOT))

from deerflow_extension_cache_aware_context.pruning import (  # noqa: E402
    STATE_KEY,
    CacheAwareContextMiddleware,
    CacheAwareOptions,
)

_DEFAULT_CONFIG = _REPO_ROOT / "config.yaml"
_DEFAULT_ENV = _REPO_ROOT / ".env"


def _extract_turn_usage(resp: AIMessage, pricing: PricingSpec) -> dict[str, Any]:
    usage = getattr(resp, "usage_metadata", None) or {}
    in_tok = int(usage.get("input_tokens", 0) or 0)
    out_tok = int(usage.get("output_tokens", 0) or 0)
    details = usage.get("input_token_details") or {}
    cache_read = int(details.get("cache_read", 0) or 0)
    if cache_read == 0:
        resp_meta = getattr(resp, "response_metadata", None) or {}
        tok_usage = resp_meta.get("token_usage") or {}
        ptd = tok_usage.get("prompt_tokens_details") or {}
        for candidate in (ptd.get("cached_tokens"), tok_usage.get("cached_tokens"), tok_usage.get("prompt_cache_hit_tokens")):
            if isinstance(candidate, int) and candidate > 0:
                cache_read = candidate
                break
    hit_rate = (cache_read / in_tok) if in_tok > 0 else 0.0
    cost = compute_effective_cost(
        input_tokens=in_tok,
        cache_read_tokens=cache_read,
        output_tokens=out_tok,
        pricing=pricing,
    )
    return {
        "input_tokens": in_tok,
        "cache_read": cache_read,
        "cache_miss": max(0, in_tok - cache_read),
        "cache_hit_rate": round(hit_rate, 4),
        "output_tokens": out_tok,
        "effective_cost_cny": round(cost, 6),
    }


def _build_system_prompt(arm_nonce: str) -> SystemMessage:
    lines = [
        f"You are a concise middleware auditor (arm={arm_nonce}). Reply in at most 12 words per turn.",
        "Follow exact line-number and module-name reporting discipline.",
    ]
    filler = "DeerFlow harness contract: middlewares execute deterministically, tool receipts verify raw outputs, prompt-cache stability depends on preserving historical message prefixes across consecutive turns. "
    lines.extend([f"[Section {i:02d}] {filler}" for i in range(1, 42)])
    return SystemMessage(content="\n".join(lines))


def _build_tool_payload(step: int) -> str:
    lines = [f"mod_{step:02d}_row_{i:03d}: file=/mnt/user-data/workspace/pkg_{step}/handler.py latency_ms={20 + (step * 11 + i * 3) % 85} cache_blocks=64 status=ok" for i in range(1, 80)]
    return "\n".join(lines)


def _apply_naive_prune(messages: list[BaseMessage], *, keep_recent_messages: int = 8) -> list[BaseMessage]:
    """Static sliding-window per-turn pruner (no turn counter, preserves last 2 turns).

    Still busts the provider KV prefix cache whenever an older ToolMessage crosses
    the sliding recency boundary, forcing the preserved recent window to be rebuilt
    at full cache-miss pricing every tool turn.
    """
    cutoff = max(0, len(messages) - keep_recent_messages)
    out: list[BaseMessage] = []
    for idx, m in enumerate(messages):
        if idx < cutoff and isinstance(m, ToolMessage) and isinstance(m.content, str) and len(m.content) > 1200:
            omitted = max(0, len(m.content) - 440)
            shortened = f"{m.content[:220]}\n[naive-pruned: {m.name} output shortened from {len(m.content)} chars ({omitted} omitted)]\n{m.content[-220:]}"
            out.append(m.model_copy(update={"content": shortened}))
        else:
            out.append(m)
    return out


def _run_arm(
    *,
    arm_name: str,
    model: Any,
    pricing: PricingSpec,
    n_turns: int = 9,
    run_id: str,
) -> dict[str, Any]:
    sys_msg = _build_system_prompt(f"{run_id}-{arm_name}")
    history: list[BaseMessage] = [HumanMessage(id="u0", content="Begin multi-module middleware audit.")]
    compaction_state: dict[str, Any] = {}
    keep_recent = 8  # Preserve the 2 most recent 4-message tool turns intact for BOTH pruner arms
    cache_aware_mw = CacheAwareContextMiddleware(
        CacheAwareOptions(
            enabled=True,
            trigger_tokens=9500,
            force_prune_tokens=40000,
            preserve_recent_messages=keep_recent,
            min_result_chars=1200,
            edge_chars=220,
            min_calls_between_epochs=10,
            cache_hit_discount_ratio=pricing.cache_hit_discount_ratio,
            amortization_horizon_turns=6,
            min_net_roi_tokens=200,
        )
    )
    runtime = SimpleNamespace(context={"thread_id": f"live-{arm_name}"})

    turns_out: list[dict[str, Any]] = []
    tool_turns = min(6, max(4, n_turns - 4))
    for turn in range(1, n_turns + 1):
        # Turns 1..tool_turns append bulky read_file payloads; remaining turns run synthesis checks
        # where preserved KV prefixes amortize the epoch compaction cleanly.
        if turn <= tool_turns:
            cid = f"call_{turn}"
            history.append(
                AIMessage(
                    id=f"ai_tc_{turn}",
                    content="",
                    tool_calls=[{"id": cid, "name": "read_file", "args": {"path": f"/mnt/user-data/workspace/pkg_{turn}/handler.py"}}],
                )
            )
            history.append(
                ToolMessage(
                    id=f"tm_{turn}",
                    content=_build_tool_payload(turn),
                    tool_call_id=cid,
                    name="read_file",
                    status="success",
                )
            )
            history.append(HumanMessage(id=f"u_{turn}", content=f"Confirm pkg_{turn} status in 8 words."))
        else:
            history.append(HumanMessage(id=f"u_{turn}", content=f"Synthesis check #{turn}: state audit readiness in 8 words."))

        if arm_name == "naive_per_turn_prune":
            outgoing = [sys_msg, *_apply_naive_prune(history, keep_recent_messages=keep_recent)]
        elif arm_name == "cache_aware_epoch":
            update = cache_aware_mw.before_model({"messages": history, STATE_KEY: compaction_state}, runtime)
            if update:
                compaction_state = update.get(STATE_KEY, compaction_state)
                if "messages" in update:
                    by_id = {m.id: m for m in update["messages"] if m.id}
                    history = [by_id.get(m.id, m) for m in history]
            outgoing = [sys_msg, *history]
        else:
            outgoing = [sys_msg, *history]

        t0 = time.perf_counter()
        resp = model.invoke(outgoing)
        dt = round(time.perf_counter() - t0, 3)
        u = _extract_turn_usage(resp, pricing)
        turns_out.append({"turn": turn, "latency_s": dt, **u})
        history.append(AIMessage(id=f"ai_reply_{turn}", content=str(resp.content or "OK.")))
        # Brief pause so DashScope's implicit KV cache index settles cleanly between turns
        time.sleep(1.0)

    tot_in = sum(t["input_tokens"] for t in turns_out)
    tot_hit = sum(t["cache_read"] for t in turns_out)
    tot_out = sum(t["output_tokens"] for t in turns_out)
    tot_cost = sum(t["effective_cost_cny"] for t in turns_out)
    tot_lat = sum(t["latency_s"] for t in turns_out)
    return {
        "arm": arm_name,
        "turns": len(turns_out),
        "total_input_tokens": tot_in,
        "total_cache_read_tokens": tot_hit,
        "overall_cache_hit_rate": round((tot_hit / tot_in) if tot_in else 0.0, 4),
        "total_output_tokens": tot_out,
        "total_effective_cost_cny": round(tot_cost, 6),
        "total_latency_s": round(tot_lat, 3),
        "epochs_executed": int(compaction_state.get("epochs_executed", 0)),
        "per_turn": turns_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run live 3-arm Qwen prompt-cache ablation.")
    parser.add_argument("--model", default="qwen-plus")
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    if _DEFAULT_ENV.is_file():
        load_dotenv(_DEFAULT_ENV, override=False)
    if not os.environ.get("DASHSCOPE_API_KEY"):
        raise RuntimeError("DASHSCOPE_API_KEY is not set in deer-flow/.env.")

    cfg = AppConfig.from_file(_DEFAULT_CONFIG)
    model_cfg = cfg.get_model_config(args.model)
    pricing = PricingSpec.from_mapping(model_cfg.pricing if model_cfg else None)
    model = create_chat_model(
        name=args.model,
        thinking_enabled=False,
        max_tokens=48,
        app_config=cfg,
        attach_tracing=False,
    )

    run_id = f"qwen-ablation-{int(time.time())}"
    arms = {}
    for arm_name in ("vanilla_baseline", "naive_per_turn_prune", "cache_aware_epoch"):
        arms[arm_name] = _run_arm(
            arm_name=arm_name,
            model=model,
            pricing=pricing,
            n_turns=args.turns,
            run_id=run_id,
        )

    report = {
        "model": args.model,
        "turns_per_arm": args.turns,
        "pricing": {
            "currency": pricing.currency,
            "input_per_million": pricing.input_per_million,
            "input_cache_hit_per_million": pricing.input_cache_hit_per_million,
            "output_per_million": pricing.output_per_million,
        },
        "summary": {
            name: {
                "total_input_tokens": data["total_input_tokens"],
                "total_cache_read_tokens": data["total_cache_read_tokens"],
                "overall_cache_hit_rate": data["overall_cache_hit_rate"],
                "total_effective_cost_cny": data["total_effective_cost_cny"],
                "total_latency_s": data["total_latency_s"],
                "epochs_executed": data["epochs_executed"],
            }
            for name, data in arms.items()
        },
        "total_experiment_cost_cny": round(sum(d["total_effective_cost_cny"] for d in arms.values()), 6),
        "arms": arms,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
