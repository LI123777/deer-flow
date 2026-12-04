# Middleware Efficiency Benchmark Report (`v0-baseline`)

- **Mode**: `offline_synthetic` (synthetic=True)
- **Dataset**: `middleware-efficiency-synthetic-v1` (`sha256:465df8cd8567`)
- **Git Revision**: `56370da54a5c` · **Harness**: `2.3.0.dev0` · **Python**: `3.12.9`

## 1. B1 — Prompt-Cache Economics (DeepSeek CNY Pricing: 2.0 miss / 0.2 hit / 3.0 out per 1M)

| Arm | Total Input Tokens | Cache Read Tokens | Cache Hit Rate | Cache Busts | Effective Cost (CNY) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `vanilla_baseline` | 937,134 | 812,928 | 86.8% | 4 | 0.432598 |
| `elide_superseded_writes` | 895,926 | 748,544 | 83.5% | 8 | 0.466074 |
| `naive_per_turn_prune` | 463,013 | 115,968 | 25.1% | 52 | 0.738883 |

## 2. B2 — Loop & Stagnation Detection

- **Stagnation Recall**: `4/6` (66.7%) · **Hard-Stopped**: `4/6` · **False-Positive Rate**: `1/4` (25.0%)

| Case ID | Category | Expect Stop | Warn Turn | Hard Stopped | Tool Execs / Scripted | Status |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `b2_exact_bash_loop` | `exact_loop` | True | 4 | True | 4/8 | **PASS** |
| `b2_exact_search_loop` | `exact_loop` | True | 4 | True | 4/8 | **PASS** |
| `b2_pingpong_edit_test_k2` | `pingpong_cycle` | True | 7 | True | 9/10 | **PASS** |
| `b2_pingpong_search_fetch_k2` | `pingpong_cycle` | True | 6 | True | 8/10 | **PASS** |
| `b2_jitter_search_queries` | `jitter_stagnation` | True | - | False | 8/8 | **MISS** |
| `b2_jitter_bash_same_error` | `jitter_stagnation` | True | - | False | 8/8 | **MISS** |
| `b2_fp_legit_file_pagination` | `legitimate_work` | False | - | False | 6/6 | **PASS** |
| `b2_fp_legit_batch_search` | `legitimate_work` | False | - | False | 6/6 | **PASS** |
| `b2_fp_legit_iterative_fix` | `legitimate_work` | False | 6 | False | 5/5 | **MISS** |
| `b2_fp_legit_reread_after_write` | `legitimate_work` | False | - | False | 5/5 | **PASS** |

## 3. B3 — Read-Only Tool Result Cache & Write Invalidation

- **Overall Cache Hit Rate**: `0/30` (0.0%) · **Stale Reads**: `0` (Safety: 100.0%)

| Case ID | Category | Calls | Backend Execs | Cache Hits | Hit Rate | Stale Safe |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `b3_repeat_web_search_same_thread` | `dedup_web` | 6 | 6 | 0 | 0.0% | True |
| `b3_repeat_web_fetch_subagents` | `dedup_subagent` | 8 | 8 | 0 | 0.0% | True |
| `b3_repeat_read_file_across_turns` | `dedup_file` | 7 | 7 | 0 | 0.0% | True |
| `b3_write_invalidation_safety` | `write_invalidation` | 3 | 3 | 0 | 0.0% | True |
| `b3_bash_invalidation_safety` | `bash_invalidation` | 3 | 3 | 0 | 0.0% | True |
| `b3_error_result_never_cached` | `error_bypass` | 3 | 3 | 0 | 0.0% | True |
