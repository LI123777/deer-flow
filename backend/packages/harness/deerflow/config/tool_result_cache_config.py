"""Configuration for read-only tool result caching middleware."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

from deerflow.config._boolean_guards import reject_boolean


class ToolResultCacheConfig(BaseModel):
    """Configuration for thread-scoped read-only tool result caching.

    Disabled by default so existing deployments and middleware-count contracts
    remain unchanged unless explicitly opted in.
    """

    enabled: bool = Field(
        default=False,
        description="Whether to enable thread-scoped caching for idempotent read-only tools",
    )
    backend: Literal["memory", "redis"] = Field(
        default="memory",
        description="Storage backend: process-local 'memory' (default) or cross-worker atomic-Lua 'redis'",
    )
    redis_url: str | None = Field(
        default=None,
        description="Redis connection URL when backend='redis' (supports $VAR resolution; excluded from release fingerprint)",
    )
    redis_key_prefix: str = Field(
        default="deerflow:tool_cache",
        min_length=1,
        description="Redis key prefix when backend='redis'",
    )
    web_ttl_seconds: float = Field(
        default=300.0,
        gt=0.0,
        description="TTL in seconds for cached web_search / web_fetch tool results",
    )
    max_entries_per_thread: int = Field(
        default=128,
        ge=1,
        description="Maximum number of cached tool results retained per thread (LRU)",
    )
    max_tracked_threads: int = Field(
        default=100,
        ge=1,
        description="Maximum number of thread caches retained in memory (LRU)",
    )
    max_entry_chars: int = Field(
        default=100_000,
        ge=1,
        description="Maximum character length of a tool result eligible for caching",
    )
    cache_web_tools: bool = Field(
        default=True,
        description="Cache normalized web_search and web_fetch responses within TTL",
    )
    cache_file_read_tools: bool = Field(
        default=True,
        description="Cache read_file, grep, glob, and ls responses with write invalidation",
    )
    vcr_mode: Literal["off", "record", "replay"] = Field(
        default="off",
        description="Optional offline evaluation cassette mode ('off' in production for zero disk I/O)",
    )
    vcr_cassette_path: str | None = Field(
        default=None,
        description="Optional JSON cassette file path used when vcr_mode is 'record' or 'replay'",
    )

    @field_validator("max_entries_per_thread", "max_tracked_threads", "max_entry_chars", mode="before")
    @classmethod
    def _reject_boolean_ints(cls, value: object, info: ValidationInfo) -> object:
        return reject_boolean(value, info, kind="an integer")

    @model_validator(mode="after")
    def _validate_backend(self) -> ToolResultCacheConfig:
        if self.backend == "redis" and (not self.redis_url or not self.redis_url.strip()):
            raise ValueError("redis_url must be configured when tool_result_cache.backend is 'redis'")
        return self
