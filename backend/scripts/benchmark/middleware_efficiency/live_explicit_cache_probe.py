"""Live DashScope long-prefix (>= 2,000 tokens) explicit vs implicit cache_control probe.

Complements our short-prefix (~50-token system prompt) finding by testing
``PatchedChatOpenAI(explicit_cache_breakpoints=True)`` vs ``False`` on a
realistic long static system prompt (~2,200 tokens, well above DashScope's
1,024-token explicit cache minimum) over 4 turns on ``qwen-plus``.

Requires ``DASHSCOPE_API_KEY`` in the repository root ``.env``. Total cost is
roughly CNY 0.01-0.02.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from deerflow.agents.middlewares.token_usage_middleware import _extract_cache_read_tokens
from deerflow.models.patched_openai import CACHE_BREAKPOINT_KEY, PatchedChatOpenAI

QWEN_INPUT_PER_M = 0.8
QWEN_CACHE_HIT_PER_M = 0.16
QWEN_OUTPUT_PER_M = 2.0


def _build_long_system_prompt(salt: str) -> str:
    sections = [
        f"You are DeerFlow's Senior Runtime Systems Auditor (session_salt={salt}). "
        "Answer each user question concisely in 1-2 sentences using ONLY the architecture reference below.\n"
    ]
    for i in range(1, 36):
        sections.append(
            f"Section {i:02d} — Middleware Contract & Cache Economics Invariant #{i}: "
            "Every prompt-cache-aware middleware must preserve byte-for-byte prefix stability between compaction epochs, "
            "record every historical ToolMessage rewrite via append_tool_transform with the original 64-hex SHA-256 digest, "
            "avoid mutating SystemMessage at index 0 after Turn 1, enforce pre+post in-flight write barriers before disk or shell mutations, "
            "and offload remote Redis or SQLite I/O via asyncio.to_thread so the FastAPI/LangGraph event loop never stalls."
        )
    return "\n".join(sections)


def _run_arm(*, api_key: str, model_name: str, explicit: bool, salt: str) -> dict[str, Any]:
    llm = PatchedChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0.0,
        max_tokens=96,
        explicit_cache_breakpoints=explicit,
    )
    sys_msg = SystemMessage(content=_build_long_system_prompt(salt))
    questions = [
        "Summarize Section 01 in one sentence.",
        "What digest length is required by Section 05?",
        "Why must remote Redis I/O use asyncio.to_thread according to Section 12?",
        "Name two invariants repeated across the specification.",
    ]
    messages: list[BaseMessage] = [sys_msg]
    turns: list[dict[str, Any]] = []
    total_in = 0
    total_hit = 0
    total_out = 0

    for idx, q in enumerate(questions, start=1):
        extra = {CACHE_BREAKPOINT_KEY: True} if (explicit and idx == 2) else {}
        hm = HumanMessage(content=q, additional_kwargs=extra)
        messages.append(hm)
        t0 = time.perf_counter()
        resp = llm.invoke(messages)
        dt = round(time.perf_counter() - t0, 2)
        assert isinstance(resp, AIMessage)
        usage = resp.usage_metadata or {}
        in_tok = int(usage.get("input_tokens", 0) or 0)
        out_tok = int(usage.get("output_tokens", 0) or 0)
        hit_tok = min(in_tok, _extract_cache_read_tokens(resp))
        total_in += in_tok
        total_hit += hit_tok
        total_out += out_tok
        turns.append(
            {
                "turn": idx,
                "input_tokens": in_tok,
                "cache_read_tokens": hit_tok,
                "output_tokens": out_tok,
                "hit_rate": round(hit_tok / in_tok, 4) if in_tok > 0 else 0.0,
                "latency_s": dt,
            }
        )
        messages.append(AIMessage(content=str(resp.content or "")))

    # Verify non-invasive projection: original system message content stayed plain str
    non_invasive_ok = isinstance(sys_msg.content, str)
    miss_tok = max(0, total_in - total_hit)
    cost = (miss_tok * QWEN_INPUT_PER_M + total_hit * QWEN_CACHE_HIT_PER_M + total_out * QWEN_OUTPUT_PER_M) / 1_000_000.0
    warm_turns = turns[1:]
    warm_in = sum(t["input_tokens"] for t in warm_turns)
    warm_hit = sum(t["cache_read_tokens"] for t in warm_turns)

    return {
        "explicit_cache_breakpoints": explicit,
        "non_invasive_original_messages_preserved": non_invasive_ok,
        "total_input_tokens": total_in,
        "total_cache_read_tokens": total_hit,
        "total_output_tokens": total_out,
        "overall_hit_rate": round(total_hit / total_in, 4) if total_in else 0.0,
        "warm_turns_hit_rate": round(warm_hit / warm_in, 4) if warm_in else 0.0,
        "cost_cny": round(cost, 6),
        "turns": turns,
    }


def render_markdown(report: dict[str, Any]) -> str:
    imp = report["implicit_arm"]
    exp = report["explicit_arm"]
    imp_row = (
        f"| `implicit` (`explicit_cache_breakpoints=False`) | {imp['overall_hit_rate'] * 100:.1f}% "
        f"| {imp['warm_turns_hit_rate'] * 100:.1f}% "
        f"| {imp['total_input_tokens']} / {imp['total_cache_read_tokens']} / {imp['total_output_tokens']} "
        f"| ¥{imp['cost_cny']:.6f} | {imp['non_invasive_original_messages_preserved']} |\n"
    )
    exp_row = (
        f"| `explicit` (`explicit_cache_breakpoints=True`) | {exp['overall_hit_rate'] * 100:.1f}% "
        f"| {exp['warm_turns_hit_rate'] * 100:.1f}% "
        f"| {exp['total_input_tokens']} / {exp['total_cache_read_tokens']} / {exp['total_output_tokens']} "
        f"| ¥{exp['cost_cny']:.6f} | {exp['non_invasive_original_messages_preserved']} |\n"
    )
    return (
        "# Live DashScope Long-Prefix (>= 2,000 Tokens) Explicit vs Implicit Cache Probe\n\n"
        f"- **Model**: `{report['model']}` (isolated per-arm system prompt salt to prevent cross-arm cache leakage)\n\n"
        "| Arm | Overall Hit Rate | Warm-Turn Hit Rate (T2-T4) | Total Input / Cache Read / Output | Real Bill (CNY) | Non-Invasive |\n"
        "| --- | ---: | ---: | ---: | ---: | :---: |\n"
        + imp_row
        + exp_row
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live long-prefix explicit cache_control probe on DashScope")
    parser.add_argument("--model", default="qwen-plus")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[4]
    load_dotenv(repo_root / ".env", override=False)
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY not found in environment or .env")

    stamp = str(int(time.time()))
    imp = _run_arm(api_key=api_key, model_name=args.model, explicit=False, salt=f"implicit-{stamp}")
    exp = _run_arm(api_key=api_key, model_name=args.model, explicit=True, salt=f"explicit-{stamp}")
    report = {
        "model": args.model,
        "timestamp": stamp,
        "implicit_arm": imp,
        "explicit_arm": exp,
        "total_cost_cny": round(imp["cost_cny"] + exp["cost_cny"], 6),
    }
    md = render_markdown(report)
    print(md)
    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.output_md:
        p = Path(args.output_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
