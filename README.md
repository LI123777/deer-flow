# DeerFlow 2.0 — Runtime Context Governance & Reliability Middleware Suite (`feat/middleware-efficiency`)

[![Module B CI](https://github.com/LI123777/deer-flow/actions/workflows/module-b-ci.yml/badge.svg?branch=feat/middleware-efficiency)](https://github.com/LI123777/deer-flow/actions/workflows/module-b-ci.yml)
[![Upstream PR #9375 Merged](https://img.shields.io/badge/Upstream_PR_%239375-Merged_2.3.0-brightgreen)](https://github.com/bytedance/deer-flow/pull/9375)
[![Upstream Regression](https://img.shields.io/badge/Turn--1_Fix_Regression-1957_passed-brightgreen)](docs/portfolio_showcase.md)
[![Live Validated](https://img.shields.io/badge/Live_API-DashScope_qwen--plus_%2B_flash-0969da)](backend/scripts/benchmark/middleware_efficiency/results/repo-audit-e2e-live.md)
[![Extension API](https://img.shields.io/badge/Extension--First-2_Standalone_Packages-8250df)](examples/deerflow-extension-repo-auditor/README.md)

> **Engineering Fork Highlights (`LI123777/deer-flow`, based on `bytedance/deer-flow` 2.0):**  
> Deep runtime middleware & multi-agent engineering upgrades targeting **KV prompt-cache economics**, **multi-turn stagnation & cross-subagent failure sharing**, **distributed concurrent tool caching**, and a **standalone Extension-First Multi-Agent Repo Auditor** — verified across deterministic offline benchmarks, live DashScope (`qwen-plus` / `qwen-flash`) multi-step runs, and green GitHub Actions CI (`uv` wheel packaging + isolated extension tests + 740 host/extension regression tests).  
> Full technical writeup: **[Portfolio Showcase](docs/portfolio_showcase.md)** | **[Benchmark Suite](backend/scripts/benchmark/middleware_efficiency/README.md)** | **[Cache-Aware Extension](examples/deerflow-extension-cache-aware-context/README.md)** | **[Repo Auditor Extension](examples/deerflow-extension-repo-auditor/README.md)** | **[Interview Defense & Resume](docs/interview_defense_guide.md)**

| Module / Upgrade | Key Engineering Contribution | Verified Impact (Offline & Live DashScope) |
| --- | --- | --- |
| **Upstream Bug Fix (`ToolErrorHandlingMiddleware`)** | Fixed Turn-2 `SystemMessage` mutation in `ToolErrorHandlingMiddleware` that busted Turn-1 KV prefix cache on every tool-using run (originally submitted as `#8945`; approach subsequently adopted upstream in `bytedance/deer-flow#9171`, commit `71d6e30ca`). | Turn-2 cache busts `4 -> 0`, `-3.2%` cost; verified **0 regressions across 1,957 related upstream tests** and credited in upstream `main` git history. |
| **Module B1: Prompt-Cache Governance & Telemetry** | Standalone `deerflow-extension-api` plugin (`cache-aware-context`) with ROI-amortized epoch compaction, adaptive runtime $p_{\text{hit}}$, opt-in explicit `cache_control` breakpoints via non-invasive `PatchedChatOpenAI` payload projection, process-shared `PromptCacheTelemetryStore`, Gateway `GET /token-usage?include_cache_telemetry=true` & `DELETE /threads/{id}` cleanup, `DeerFlowClient.stream()` `cache_read_tokens`, and **Frontend Web UI Cache Efficiency Card** (`TokenUsageIndicator`). | Offline 12-40 turns: **-14.4% cost (DeepSeek) / -27.0% (Qwen)** vs vanilla (**-29.9%** vs naive, **-45.6%** tokens). Live `qwen-plus` 5-file audit: **-39.4% cost**, **99.2%** post-epoch hit rate. Live `qwen-plus` long-prefix (~4k tok) explicit breakpoints: warm-turn hit **`31.4% -> 97.7%`**, **-47.8% bill**. |
| **Module B2: Stagnation Detection v2 & Cross-Subagent Blackboard** | Upgraded `LoopDetectionMiddleware` with edit-boundary error-class progress, period-2/3 ping-pong detection, Layer 1.5c divergent-command identical-error stagnation, and opt-in `SubagentFailureBlackboard` + `SubagentBlackboardMiddleware` (request-only trailing `HumanMessage` advisory, zero `SystemMessage` mutation, auto-invalidated on file writes). **Upstream merged:** PR `#9375` landed in `bytedance:main` as `b782c37` (2026-12-20, `2.3.0` milestone; 4 files `+1,208 / -30`; final head `6bea005`, **27 CI checks passed**) after 3 rounds of adversarial Code Review hardening: cross-edit error churn, `*Warning`/`unknown` filtering, canonical warn-once keys, call-hash-free raw-result clustering, per-tool mixed-batch attribution, distinct-target guards, and malformed-URL protection. | Offline recall **`66.7% -> 100%`**, FP **`25% -> 0%`**. Live `qwen-plus` traps: **-50.0% to -72.7% tool execs**, **-56.1% to -80.1% cost**, **0 FP** on real 2-bug debugging; sibling subagents avoid repeating trapped commands. |
| **Module B3: Distributed Tool Cache + Singleflight + VCR** | Opt-in thread-scoped `ToolResultCacheMiddleware` with pluggable `InMemory` & **atomic 7-Lua-script `RedisToolResultCacheBackend`** (fail-open, `asyncio.to_thread` non-blocking, wall-clock distributed TTL), **pre+post in-flight write barrier** (preventing parallel `[str_replace, read_file]` races), sync/async **Singleflight coalescing**, and zero-I/O-hot-path VCR `record/replay`. | Cross-subagent redundant reads deduplicated (**-42.9% to -44.4%** backend reads), **`0` stale reads** after live `str_replace` & `bash`; real **Redis 7.4.12** multi-process CI stress: **718 reads / `0` stale** (P50 `0.79 ms`), 4-process hot-key dedup **93.0%** (`186/200`, P50 `0.59 ms`). |
| **Vertical Showcase: `deerflow-extension-repo-auditor` + 3-Arm E2E Ablation** | Zero-host-import `deerflow-extension-api` multi-agent package combining Python AST dependency DAG planning + shared hot-file detection + SQLite WAL transactional board (`BEGIN IMMEDIATE` atomic claiming + `exit_code == 0` verification gate), evaluated via 3-arm E2E ablation (`vanilla` vs `full_stack` vs `tiered`). | Live DashScope (`qwen-plus` Fixer + `qwen-flash` read-only Explorers): **-37.5% real cost** (¥0.007178 → ¥0.004484), **-30.2% latency** (38.49s → 26.87s), **44.4% B3 hit rate** (9 → 5 backend reads), **100% disk `pytest` PASS**; scales to **857 real production files** (`2.67 s` Linux CI, 38 shards, 31 DAG layers) + **16-thread SQLite WAL (`0` duplicates/errors, P50 `0.38 ms`)**. |

### Core Source Files (30-Second Reviewer Map)

| Area | File | What to Inspect |
| --- | --- | --- |
| Upstream Bug Fix | [`tool_error_handling_middleware.py`](backend/packages/harness/deerflow/agents/middlewares/tool_error_handling_middleware.py) | Turn-1 `_TOOL_RESULT_CONTRACT` injection preventing Turn-2 KV prefix bust |
| B1 Extension Core | [`pruning.py`](examples/deerflow-extension-cache-aware-context/deerflow_extension_cache_aware_context/pruning.py) | ROI-amortized epoch compaction, adaptive $p_{\text{hit}}$, and cache breakpoint marking |
| Explicit Breakpoints | [`patched_openai.py`](backend/packages/harness/deerflow/models/patched_openai.py) | Non-invasive `cache_control: {"type": "ephemeral"}` outgoing payload projection |
| Prefix Diff & Telemetry | [`token_usage_middleware.py`](backend/packages/harness/deerflow/agents/middlewares/token_usage_middleware.py) | Per-turn SHA-256 prefix-diff attribution + bounded `PromptCacheTelemetryStore` |
| B2 Loop Detection v2 | [`loop_detection_middleware.py`](backend/packages/harness/deerflow/agents/middlewares/loop_detection_middleware.py) | Upstream-merged `bytedance/deer-flow#9375` (`b782c37`, `2.3.0` milestone, 27 CI checks): edit-boundary error-class progress, period-2/3 ping-pong, Layer 1.5c stagnation, and 3 rounds of review hardening (cross-edit error churn, per-tool mixed-batch attribution, distinct-target guard, malformed-URL and `unknown` exit guards) |
| Cross-Subagent Blackboard | [`subagent_blackboard.py`](backend/packages/harness/deerflow/agents/middlewares/subagent_blackboard.py) | Sanitized trailing `HumanMessage` advisory + write auto-invalidation |
| B3 Cache & Singleflight | [`tool_result_cache_middleware.py`](backend/packages/harness/deerflow/agents/middlewares/tool_result_cache_middleware.py) | Pre+post write barrier, sync/async Singleflight coalescing, and zero-I/O VCR |
| Distributed Redis Lua | [`tool_result_cache_backend.py`](backend/packages/harness/deerflow/agents/middlewares/tool_result_cache_backend.py) | 7 atomic Lua scripts, `asyncio.to_thread` async offload, and fail-open wrapper |
| Gateway & Web UI | [`thread_runs.py`](backend/app/gateway/routers/thread_runs.py) & [`token-usage-indicator.tsx`](frontend/src/components/workspace/token-usage-indicator.tsx) | Live `/token-usage` cache telemetry API + React Cache Efficiency Card |
| Repo Auditor Extension | [`scanner.py`](examples/deerflow-extension-repo-auditor/deerflow_extension_repo_auditor/scanner.py) & [`board.py`](examples/deerflow-extension-repo-auditor/deerflow_extension_repo_auditor/board.py) | Zero-host-import AST DAG planner + SQLite WAL `BEGIN IMMEDIATE` verification gate |

![B1 Prompt-Cache Economics](backend/scripts/benchmark/middleware_efficiency/results/charts/b1_cost_and_hit_rate.svg)

![Live qwen-plus End-to-End Validation](backend/scripts/benchmark/middleware_efficiency/results/charts/live_qwen_end_to_end.svg)

---

<!-- Original Upstream DeerFlow 2.0 README below -->

English | [中文](README_zh.md) | [日本語](README_ja.md) | [Français](README_fr.md) | [Русский](README_ru.md) | [Português](README_pt.md) | [한국어](README_ko.md)

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](backend/pyproject.toml)
[![Node.js](https://img.shields.io/badge/Node.js-22%2B-339933?logo=node.js&logoColor=white)](Makefile)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<a href="https://trendshift.io/repositories/14699" target="_blank"><img src="https://trendshift.io/api/badge/repositories/14699" alt="bytedance%2Fdeer-flow | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
> On February 28th, 2026, DeerFlow claimed the 🏆 #1 spot on GitHub Trending following the launch of version 2. Thanks a million to our incredible community — you made this happen! 💪🔥

DeerFlow (**D**eep **E**xploration and **E**fficient **R**esearch **Flow**) is an open-source **super agent harness** that orchestrates **sub-agents**, **memory**, and **sandboxes** to do almost anything — powered by **extensible skills**.

https://github.com/user-attachments/assets/a8bcadc4-e040-4cf2-8fda-dd768b999c18

> [!NOTE]
> **DeerFlow 2.0 is a ground-up rewrite.** It shares no code with v1. If you're looking for the original Deep Research framework, it's maintained on the [`1.x` branch](https://github.com/bytedance/deer-flow/tree/main-1.x) — contributions there are still welcome. Active development has moved to 2.0.

## Official Website

Learn more and see **real demos** on our [**official website**](https://deerflow.tech).
The landing-page case studies open as allowlisted, read-only showcases without requiring a sign-in.

## Sister Projects

<img width="446" height="280" alt="image" align="middle" src="https://github.com/user-attachments/assets/077edef4-d560-41af-bb0d-d0a5f14fcc20" />

- [**LLM Space**](https://github.com/deer-flow/llm-space) - Meet our secret weapon behind DeerFlow — one desktop tool to prototype agent ideas, inspect each harness step, replay failures, and benchmark performance.

## BytePlus Agent Plan

- One key for LLMs, Seedream images/slides & Seedance 2.5 video
- [BytePlus Agent Plan](https://www.byteplus.com/en/activity/agentplan?utm_campaign=deer_flow&utm_content=deer_flow&utm_medium=devrel&utm_source=OWO&utm_term=deer_flow)
- [中国大陆地区请点击这里](https://www.volcengine.com/activity/codingplan?utm_campaign=deer_flow&utm_content=deer_flow&utm_medium=devrel&utm_source=OWO&utm_term=deer_flow)

## InfoQuest

DeerFlow has newly integrated the intelligent search and crawling toolset independently developed by BytePlus — [InfoQuest (supports free online experience)](https://docs.byteplus.com/en/docs/InfoQuest/What_is_Info_Quest)

<a href="https://docs.byteplus.com/en/docs/InfoQuest/What_is_Info_Quest" target="_blank">
  <img
    src="https://sf16-sg.tiktokcdn.com/obj/eden-sg/hubseh7bsbps/20251208-160108.png"   alt="InfoQuest_banner"
  />
</a>

---

## One-Line Agent Setup

If you use Claude Code, Codex, Cursor, Windsurf, or another coding agent, you can hand it the setup instructions in one sentence:

```text
Help me clone DeerFlow if needed, then bootstrap it for local development by following https://raw.githubusercontent.com/bytedance/deer-flow/main/Install.md
```

That prompt is intended for coding agents. It tells the agent to clone the repo if needed, choose Docker when available, and stop with the exact next command plus any missing config the user still needs to provide.

## Quick Start

```bash
git clone https://github.com/bytedance/deer-flow.git
cd deer-flow
make setup          # interactive wizard: writes config.yaml and .env (about 2 minutes)
```

Then start DeerFlow with Docker (recommended) or run it locally:

```bash
# Docker
make docker-init    # pull the sandbox image (once, or when the image updates)
make docker-start   # start services
```

```bash
# Local development
make check          # verifies Node.js 22+, pnpm, uv, nginx
make install
make dev
```

The local commands use the pnpm version pinned in `frontend/package.json`. If a
different global pnpm is on `PATH`, they use Corepack when available; otherwise
they report the version mismatch before installing frontend dependencies.

Run `make doctor` after setting model credentials. It reports obvious placeholder
API keys as incomplete configuration; replace them with real keys before testing
model calls.

Open http://localhost:2026.

- All configuration options, providers and manual setup: [Configuration](docs/guide/configuration.md)
- Docker details, sizing, upgrades, startup modes and production deployment: [Running the Application](docs/guide/deployment.md)
- Upgrading a custom Redis checkpoint cache prefix: [Redis checkpoint history cache upgrade](docs/guide/deployment.md#redis-checkpoint-history-cache-upgrade)
- Running on a server or exposing it beyond localhost: read the [Security Notice](docs/guide/security.md) first

## From Deep Research to Super Agent Harness

DeerFlow started as a Deep Research framework — and the community ran with it. Since launch, developers have pushed it far beyond research: building data pipelines, generating slide decks, spinning up dashboards, automating content workflows. Things we never anticipated.

That told us something important: DeerFlow wasn't just a research tool. It was a **harness** — a runtime that gives agents the infrastructure to actually get work done.

So we rebuilt it from scratch.

DeerFlow 2.0 is no longer a framework you wire together. It's a super agent harness — batteries included, fully extensible. Built on LangGraph and LangChain, it ships with everything an agent needs out of the box: a filesystem, memory, skills, sandbox-aware execution, and the ability to plan and spawn sub-agents for complex, multi-step tasks.

Use it as-is. Or tear it apart and make it yours.

## Guides

Each guide is the full reference for its topic. Open the one you need.

| Topic | Guide |
| --- | --- |
| Models, providers, `config.yaml`, environment variables | [Configuration](docs/guide/configuration.md) |
| DeepSeek web search, thinking mode and citation excerpts | [DeepSeek Web Search](backend/docs/CONFIGURATION.md#deepseek-web-search) |
| DDG web search source filters | [DuckDuckGo source filters](backend/docs/CONFIGURATION.md#duckduckgo-source-filters) |
| Docker, local development, upgrades, production deployment | [Running the Application](docs/guide/deployment.md) |
| Workspace file tools, isolated shell providers, uploads and outputs | [Sandbox](docs/guide/sandbox.md) |
| boxd machines, bounded output copies and cleanup retries | [boxd sandbox provider](backend/packages/harness/deerflow/community/boxd_sandbox/README.md) |
| BytePlus veFaaS cloud sandboxes, SigV4 control plane and optional TOS mounts | [veFaaS sandbox provider](backend/packages/harness/deerflow/community/vefaas_sandbox/README.md) |
| Skills, built-in tools, script workflows, Claude Code integration | [Skills & Tools](docs/guide/skills-and-tools.md) |
| MCP servers and model-specific image handling | [MCP Server](docs/guide/mcp.md), [Image results](backend/docs/MCP_SERVER.md#image-results-and-model-capabilities) |
| Sub-agents, task delegation and optional SQLite checkpoint history | [Sub-Agents](docs/guide/subagents.md), [Inspect one thread's child history](docs/guide/subagents.md#inspect-one-threads-child-history), [Tool restrictions](docs/guide/subagents.md#tool-restrictions) |
| Agent teams, SQLite/PostgreSQL persistence and shutdown behavior | [Agent teams extension](examples/deerflow-extension-agent-teams/README.md) |
| Long-term memory | [Long-Term Memory](docs/guide/memory.md) |
| Session goals, context compaction, todo counters, task notes, evidence-based decisions | [Context, Goals and Agent Decisions](docs/guide/context.md) |
| Private knowledge retrieval (RAGFlow) | [Private Knowledge Retrieval](docs/guide/knowledge-retrieval.md) |
| Agentic browser control | [Agentic Browser Control](docs/guide/browser-control.md) |
| Projects, instructions, document shelf | [Projects](docs/guide/projects.md) |
| Scheduled tasks | [Scheduled Tasks](docs/guide/scheduled-tasks.md) |
| Feishu, Slack, Telegram, Discord, DingTalk and other IM channels | [IM Channels](docs/guide/im-channels.md) |
| GitHub webhooks and tool setup | [GitHub Event-Driven Agents](backend/docs/GITHUB_AGENTS.md) |
| File attachments, downloads and Office previews | [File Previews](docs/guide/file-previews.md) |
| Token usage dashboard, workspace, chat archive | [Workspace UI](docs/guide/workspace.md) |
| Terminal workbench | [Terminal Workbench (TUI)](docs/guide/tui.md) |
| Personal access tokens, stream actions, embedded Python client | [API Access and Python Client](docs/guide/api-and-client.md) |
| Trace correlation, LangSmith, Langfuse, Monocle | [Tracing and Observability](docs/guide/observability.md) |
| Deployment risks, admin model, security recommendations | [Security Notice](docs/guide/security.md) |

## Recommended Models

DeerFlow is model-agnostic — it works with any LLM that implements the OpenAI-compatible API. That said, it performs best with models that support:

- **Long context windows** (100k+ tokens) for deep research and multi-step tasks
- **Reasoning capabilities** for adaptive planning and complex decomposition
- **Multimodal inputs** for image understanding and video comprehension
- **Strong tool-use** for reliable function calling and structured outputs

## More Documentation

- [Install.md](Install.md) - Setup instructions written for coding agents
- [Configuration Reference](backend/docs/CONFIGURATION.md) - Every `config.yaml` option
- [Backend Architecture](backend/README.md) - Backend architecture and API reference
- [Conversation Sharing](docs/guide/sharing.md) - Expiring snapshots, file links and previews, and workspace copies
- [Architecture Overview](docs/ARCHITECTURE.md) - How the services fit together
- [Contributing Guide](CONTRIBUTING.md) - Development environment, workflow and tests
- [Changelog](CHANGELOG.md) - Release notes

## ⚠️ Security Notice

DeerFlow can execute commands and read and write files. It is designed to run in a local trusted environment, and a Gateway admin account is equivalent to code execution on the host. Before you deploy it on a server or expose it to a network, read the full [Security Notice](docs/guide/security.md) and [SECURITY.md](SECURITY.md).

Runtime tool approval is disabled by default. The Gateway warns at startup when it is disabled. See [Skills & Tools](docs/guide/skills-and-tools.md) for configuration.

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, workflow, and guidelines.

## License

This project is open source and available under the [MIT License](LICENSE).

## Acknowledgments

DeerFlow is built upon the incredible work of the open-source community. We are deeply grateful to all the projects and contributors whose efforts have made DeerFlow possible. Truly, we stand on the shoulders of giants.

We would like to extend our sincere appreciation to the following projects for their invaluable contributions:

- **[LangChain](https://github.com/langchain-ai/langchain)**: Their exceptional framework powers our LLM interactions and chains, enabling seamless integration and functionality.
- **[LangGraph](https://github.com/langchain-ai/langgraph)**: Their innovative approach to multi-agent orchestration has been instrumental in enabling DeerFlow's sophisticated workflows.

These projects exemplify the transformative power of open-source collaboration, and we are proud to build upon their foundations.

### Key Contributors

A heartfelt thank you goes out to the core authors of `DeerFlow`, whose vision, passion, and dedication have brought this project to life:

- **[Daniel Walnut](https://github.com/hetaoBackend/)**
- **[Henry Li](https://github.com/magiccube/)**

Your unwavering commitment and expertise have been the driving force behind DeerFlow's success. We are honored to have you at the helm of this journey.

## Star History

[![Star History Chart](https://star-history.dera.page/svg?repos=bytedance/deer-flow&type=Date)](https://star-history.dera.page/#bytedance/deer-flow&Date)
