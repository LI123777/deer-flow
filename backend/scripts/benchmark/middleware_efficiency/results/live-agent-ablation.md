# Live Real-Agent Multi-Step Ablation (`qwen-plus`)

- **Mode**: `live_real_agent` (real `qwen-plus` LLM + real LangChain `create_agent` + real local tools)
- **Total Experiment Cost**: `¥0.027536 CNY`

## 1. B2 — Live Stagnation Trap (Unfixable Missing SDK / 403 Docs)

| Arm | Tool Execs | Model Calls | Warned | Hard Stopped | Stop Reason | Effective Cost (CNY) | Latency (s) |
| --- | ---: | ---: | :---: | :---: | --- | ---: | ---: |
| `baseline_b2` (pre-upgrade) | 11 | 12 | False | False | `None` | 0.012655 | 43.01 |
| `upgraded_b2` (Module B2) | 5 | 6 | True | True | `loop_capped` | 0.003681 | 15.47 |

## 2. B2 — Live Iterative Debugging False-Positive Guard (2 Sequential Real Bugs)

- **Tests Passed on Disk**: `True` · **Tool Execs**: `6` · **False Positive**: `False` · **Cost**: `¥0.005320 CNY`

## 3. B3 — Live Cross-Subagent Tool Result Cache & Post-Write Invalidation

| Arm | Total Tool Calls | Backend Execs | Cache Hits | Hit Rate | Stale Reads | Post-Write Fresh | Cost (CNY) | Latency (s) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `b3_cache_disabled` | 7 | 7 | 0 | 0.0% | 0 | True | 0.003288 | 10.75 |
| `b3_cache_enabled` | 7 | 4 | 3 | 42.9% | 0 | True | 0.002592 | 11.20 |
