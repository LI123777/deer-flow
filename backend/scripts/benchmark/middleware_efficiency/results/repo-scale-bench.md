# Repo-Auditor Real Production Scale & SQLite WAL Concurrency Benchmark

- **Target Production Codebase**: `backend/packages/harness/deerflow` (**857 Python files**)
- **AST Dependency DAG**: `38` module shards across `31` topological layers, `29` shared hot shards (`835` hot files), median scan time **`7151.06 ms`**
- **SQLite WAL Atomic Claiming**: `16` threads racing for `20` items (`320` attempts) -> `exact_one_winner=True`, `duplicate_claims=0`, `sqlite_errors=0`
- **Claim Latency**: P50 `1.147 ms`, P95 `113.803 ms`, P99 `538.683 ms`
- **Verification Gate**: rejected `exit_code=1` (`True`), accepted `exit_code=0` (`True`)
