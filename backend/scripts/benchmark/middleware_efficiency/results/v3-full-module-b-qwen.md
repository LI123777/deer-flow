# Middleware Efficiency Benchmark Report (`v3-full-module-b-qwen`)

- **Mode**: `offline_synthetic` (synthetic=True)
- **Dataset**: `middleware-efficiency-synthetic-v1` (`sha256:9b8503d0ab33`)
- **Git Revision**: `56370da54a5c` · **Harness**: `2.3.0.dev0` · **Python**: `3.12.9`

## 1. B1 — Prompt-Cache Economics (CNY Pricing: 0.8 miss / 0.16 hit / 2.0 out per 1M)

| Arm | Total Input Tokens | Cache Read Tokens | Cache Hit Rate | Cache Busts | Effective Cost (CNY) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `vanilla_baseline` | 3,710,994 | 3,450,240 | 93.0% | 0 | 0.792800 |
| `elide_superseded_writes` | 3,567,346 | 3,222,976 | 90.3% | 8 | 0.823330 |
| `naive_per_turn_prune` | 1,509,035 | 848,896 | 56.2% | 100 | 0.696096 |
| `cache_aware_epoch` | 2,021,800 | 1,673,600 | 82.8% | 14 | 0.578493 |

## 2. B2 — Loop & Stagnation Detection

- **Stagnation Recall**: `6/6` (100.0%) · **Hard-Stopped**: `6/6` · **False-Positive Rate**: `0/4` (0.0%)

| Case ID | Category | Expect Stop | Warn Turn | Hard Stopped | Tool Execs / Scripted | Status |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `b2_exact_bash_loop` | `exact_loop` | True | 4 | True | 4/8 | **PASS** |
| `b2_exact_search_loop` | `exact_loop` | True | 4 | True | 4/8 | **PASS** |
| `b2_pingpong_edit_test_k2` | `pingpong_cycle` | True | 6 | True | 6/10 | **PASS** |
| `b2_pingpong_search_fetch_k2` | `pingpong_cycle` | True | 6 | True | 6/10 | **PASS** |
| `b2_jitter_search_queries` | `jitter_stagnation` | True | 4 | True | 5/8 | **PASS** |
| `b2_jitter_bash_same_error` | `jitter_stagnation` | True | 4 | True | 4/8 | **PASS** |
| `b2_fp_legit_file_pagination` | `legitimate_work` | False | - | False | 6/6 | **PASS** |
| `b2_fp_legit_batch_search` | `legitimate_work` | False | - | False | 6/6 | **PASS** |
| `b2_fp_legit_iterative_fix` | `legitimate_work` | False | - | False | 5/5 | **PASS** |
| `b2_fp_legit_reread_after_write` | `legitimate_work` | False | - | False | 5/5 | **PASS** |

## 3. B3 — Read-Only Tool Result Cache & Write Invalidation

- **Overall Cache Hit Rate**: `12/30` (40.0%) · **Stale Reads**: `0` (Safety: 100.0%)

| Case ID | Category | Calls | Backend Execs | Cache Hits | Hit Rate | Stale Safe |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `b3_repeat_web_search_same_thread` | `dedup_web` | 6 | 3 | 3 | 50.0% | True |
| `b3_repeat_web_fetch_subagents` | `dedup_subagent` | 8 | 4 | 4 | 50.0% | True |
| `b3_repeat_read_file_across_turns` | `dedup_file` | 7 | 3 | 4 | 57.1% | True |
| `b3_write_invalidation_safety` | `write_invalidation` | 3 | 3 | 0 | 0.0% | True |
| `b3_bash_invalidation_safety` | `bash_invalidation` | 3 | 3 | 0 | 0.0% | True |
| `b3_error_result_never_cached` | `error_bypass` | 3 | 2 | 1 | 33.3% | True |
