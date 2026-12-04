# Cache-Aware Context Pruning (`deerflow-extension-cache-aware-context`)

A zero-external-API, Extension-First DeerFlow plugin (`deerflow-extension-api` `0.2.2+`)
that performs **epoch-batched read-only tool-result pruning** optimized for
provider KV prefix caching (Qwen DashScope implicit/explicit cache, DeepSeek,
OpenAI, Anthropic).

## Why naive per-turn pruning backfires

Rewriting an older `ToolMessage` in place invalidates the provider's KV prefix
cache from the earliest mutated message onward. When naive pruning shortens one
message per turn:

- Raw input tokens shrink by ~45–50%, **but**
- Provider KV prefix cache hit rate collapses (verified live on `qwen-plus`:
  **97.0% → 0.0%**, increasing billed cost by **+133.3%** on the busted turn).

## Amortization ROI Rule

Before mutating any historical prefix, `plan_epoch_compaction` evaluates
contiguous candidate batches against the prefix-cache amortization inequality
(cache-hit discount $\alpha$, expected epoch horizon $H$):

$$\text{Net ROI} = (H + 1)\alpha \cdot \Delta T - (1 - \alpha) \cdot T_{\text{after}}'$$

- Between epochs (`min_calls_between_epochs`), the prefix stays **100% byte-stable**
  so every turn enjoys maximum KV cache hits.
- When `Net ROI >= min_net_roi_tokens` (or total tokens approach
  `force_prune_tokens`), eligible old read-only tool results are compacted in
  **one single epoch batch**, stamping `cache_aware_shortened`,
  `cache_aware_original_chars`, and `cache_aware_original_sha256` into
  `additional_kwargs`.
- Protected content (first message, recent suffix, `SKILL.md` reads, errors,
  host-marked partial/error outcomes, multimodal outputs) is never pruned.

## Configuration (`config.yaml`)

```yaml
plugins:
  - use: deerflow_extension_cache_aware_context:install
    enabled: true
    config:
      enabled: true
      trigger_tokens: 12000
      min_calls_between_epochs: 6
      cache_hit_discount_ratio: 0.2
      amortization_horizon_turns: 6
```
