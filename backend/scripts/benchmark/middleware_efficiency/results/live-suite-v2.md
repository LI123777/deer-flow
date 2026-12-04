# 8-Task Live DashScope `qwen-plus` Multi-Step Ablation (`live-suite-v2`)

- **Model**: `qwen-plus` | **Total Experiment Cost**: `¥0.107390 CNY`

## Summary Table

| Task | Baseline | Upgraded (Module B) | Key Delta |
| --- | --- | --- | --- |
| T1: B1 Real Codebase Audit (6 turns) | 39,991 tok, ¥0.02697 | 29,262 tok, ¥0.01635 (epochs=1) | tokens -26.8%, cost -39.4% |
| T2: B1 Prefix-Diff Attribution | - | epochs=1, causes=['tool_transform:CacheAwareContextMiddleware:cache_aware_epoch_compacted'] | transform_attributed=True |
| T3: B2 SDK/403 Stagnation Trap | 10 execs, ¥0.00930, 26.1s | 5 execs, ¥0.00408, 16.4s (stop=`None`) | execs -50.0%, cost -56.1% |
| T4: B2 Edit-Test Ping-Pong Trap | 11 execs, ¥0.01159, 29.8s | 3 execs, ¥0.00231, 11.5s (stop=`None`) | execs -72.7%, cost -80.1% |
| T5: B2 2-Bug Iterative Debug FP Guard | - | passed=True, execs=7, FP=False | 0 false positives |
| T6: B3 Cross-Subagent + Write + VCR | 7/7 backend, stale=0 | 4/7 backend (42.9% hit), stale=0, vcr=2 | backend execs -42.9%, 0 stale |
| T7: B3 Bash Conservative Invalidation | - | hits=1, inv=2, fresh_v2=True, stale=0 | 0 stale reads |
| T8: Combined E2E (B1+B2+B3) | 8 backend, ¥0.00766, 30.7s | 5 backend (hits=2), ¥0.00736, 31.9s | backend -37.5%, cost -3.8% |
