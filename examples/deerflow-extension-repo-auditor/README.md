# `deerflow-extension-repo-auditor`

Extension-First multi-agent repository audit and verified auto-repair plugin for DeerFlow 2.0.
Zero imports from DeerFlow host internals — depends only on `deerflow-extension-api`, `pydantic`, and the Python standard library.

## Capabilities

1. **Static AST DAG Planner (`plan_repo_audit`)**: Partitions a repository into module shards, builds a topological dependency DAG, identifies shared hot files read across parallel subagents (maximizing `ToolResultCacheMiddleware` hit rates), and pairs each shard with `pytest` verification targets at zero LLM token cost.
2. **SQLite WAL Transactional Audit Board (`record_audit_finding`, `claim_audit_item`, `submit_fix_verification`, `get_audit_board`)**:
   - Owner + thread scoped `(user_id, thread_id)` isolation;
   - Atomic `BEGIN IMMEDIATE` item claiming so parallel fixer subagents never edit the same bug twice;
   - Hard verification gate rejecting `verified` unless `exit_code == 0`, `passed_count >= 1`, `failed_count == 0`, and `changed_files` is non-empty.
3. **Gateway Actions (`status`, `report`)**: Exposes structured board status counts and Markdown + JSON audit/repair reports.

## Configuration (`config.yaml`)

```yaml
plugins:
  - use: deerflow_extension_repo_auditor:install
    enabled: true
    config:
      enabled: true
      workspace_root: /mnt/user-data/workspace
      storage_path: /var/lib/deerflow/repo-auditor.sqlite
      explorer_model_tier: qwen-turbo
      fixer_model_tier: qwen-plus
```
