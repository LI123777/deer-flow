"""Standalone cache-aware context pruning extension. No imports from DeerFlow host internals."""

from __future__ import annotations

from deerflow_extension_api import (
    AgentScope,
    BackendAction,
    MiddlewarePlacement,
    Placement,
    PluginContribution,
    SettingsField,
    extension,
)

from .pruning import CacheAwareContextMiddleware, CacheAwareOptions, CacheAwareTelemetry


class Contributor:
    def __init__(self, options: CacheAwareOptions, *, telemetry: CacheAwareTelemetry | None = None) -> None:
        self.options = options
        self.telemetry = telemetry or CacheAwareTelemetry()

    def contribute_middlewares(self, app_store, context):
        if not self.options.enabled or context.scope != AgentScope.LEAD:
            return ()
        return (
            MiddlewarePlacement(
                CacheAwareContextMiddleware(self.options, telemetry=self.telemetry),
                Placement.MODEL_LOGICAL,
                AgentScope.LEAD,
            ),
        )


@extension(api="0.2.13", name="cache-aware-context")
def install(registry, config):
    options = CacheAwareOptions.model_validate(dict(config))
    telemetry = CacheAwareTelemetry()

    async def status(payload, context):
        thread_id: str | None = None
        if payload:
            if not isinstance(payload, dict) or set(payload.keys()) - {"thread_id"}:
                raise ValueError("Status accepts either no arguments or {'thread_id': str}")
            raw_tid = payload.get("thread_id")
            if raw_tid is not None:
                if not isinstance(raw_tid, str) or not raw_tid.strip():
                    raise ValueError("thread_id must be a non-empty string")
                thread_id = raw_tid.strip()
        return {
            "enabled": options.enabled,
            "trigger_tokens": options.trigger_tokens,
            "min_calls_between_epochs": options.min_calls_between_epochs,
            "cache_hit_discount_ratio": options.cache_hit_discount_ratio,
            "amortization_horizon_turns": options.amortization_horizon_turns,
            "adaptive_stickiness": options.adaptive_stickiness,
            "emit_cache_breakpoints": options.emit_cache_breakpoints,
            "telemetry": telemetry.snapshot(thread_id=thread_id),
        }

    if (
        registry.plugin(
            PluginContribution(
                namespace="community.cache-aware-context",
                title="前缀缓存感知裁剪 / Cache-aware context pruning",
                description="基于 KV 前缀缓存摊销 ROI 的 Epoch 批量裁剪插件，无需第三方付费 API。",
                enabled=options.enabled,
                fields=(
                    SettingsField("trigger_tokens", "触发阈值 / Token threshold", "integer", options.trigger_tokens, minimum=500, maximum=2_000_000),
                    SettingsField("min_calls_between_epochs", "纪元冷却步数 / Epoch cooldown calls", "integer", options.min_calls_between_epochs, minimum=1, maximum=1000),
                ),
                backend=(BackendAction("status", status),),
            )
        )
        is not True
    ):
        raise RuntimeError("cache-aware-context requires the full-stack plugin host contract")
    registry.middlewares(Contributor(options, telemetry=telemetry))
