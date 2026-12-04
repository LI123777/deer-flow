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

from .pruning import CacheAwareContextMiddleware, CacheAwareOptions


class Contributor:
    def __init__(self, options: CacheAwareOptions) -> None:
        self.options = options

    def contribute_middlewares(self, app_store, context):
        if not self.options.enabled or context.scope != AgentScope.LEAD:
            return ()
        return (
            MiddlewarePlacement(
                CacheAwareContextMiddleware(self.options),
                Placement.MODEL_LOGICAL,
                AgentScope.LEAD,
            ),
        )


@extension(api="0.2.13", name="cache-aware-context")
def install(registry, config):
    options = CacheAwareOptions.model_validate(dict(config))

    async def status(payload, context):
        if payload:
            raise ValueError("Status takes no arguments")
        return {
            "enabled": options.enabled,
            "trigger_tokens": options.trigger_tokens,
            "min_calls_between_epochs": options.min_calls_between_epochs,
            "cache_hit_discount_ratio": options.cache_hit_discount_ratio,
            "amortization_horizon_turns": options.amortization_horizon_turns,
            "adaptive_stickiness": options.adaptive_stickiness,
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
    registry.middlewares(Contributor(options))
