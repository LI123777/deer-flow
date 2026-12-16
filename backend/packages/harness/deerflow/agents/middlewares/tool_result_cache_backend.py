"""Pluggable storage backends for thread-scoped ``ToolResultCacheMiddleware``.

The default backend is process-local memory (zero latency, zero dependencies).
For multi-worker Gateway deployments and durable ``batch_task`` workers that
execute subagents in separate processes, ``RedisToolResultCacheBackend`` shares
read-only cache entries, ``file_epoch`` / ``workspace_epoch`` invalidations,
and pre+post in-flight write barriers across processes via atomic Lua scripts.

Every remote operation fails open on transport errors so a transient Redis
outage never interrupts tool execution.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CachedPayload:
    """Serialized cache record returned by a pluggable backend."""

    content: Any
    additional_kwargs: dict[str, Any]
    created_at: float
    ttl_seconds: float | None
    kind: str
    target_path: str | None
    file_epoch: int
    workspace_epoch: int


@runtime_checkable
class ToolResultCacheBackend(Protocol):
    """Cross-worker cache storage and atomic write-barrier contract."""

    is_remote: bool

    def capture_epochs(self, thread_id: str, *, target_path: str | None) -> tuple[int, int]: ...

    def get(
        self,
        thread_id: str,
        key: str,
        *,
        kind: str,
        target_path: str | None,
        now: float,
    ) -> CachedPayload | None: ...

    def put(
        self,
        thread_id: str,
        key: str,
        payload: CachedPayload,
        *,
        max_entries_per_thread: int,
    ) -> bool: ...

    def begin_file_write(self, thread_id: str, path: str | None) -> None: ...

    def end_file_write(self, thread_id: str, path: str | None) -> None: ...

    def begin_workspace_write(self, thread_id: str) -> None: ...

    def end_workspace_write(self, thread_id: str) -> None: ...

    def invalidate_file(self, thread_id: str, path: str | None) -> None: ...

    def invalidate_workspace(self, thread_id: str) -> None: ...

    def reset(self, thread_id: str | None = None) -> None: ...


# ---------------------------------------------------------------------------
# Atomic Redis Lua scripts
# ---------------------------------------------------------------------------
# Key schema per thread:
#   {prefix}:{tid}:meta        HASH -> workspace_epoch, inflight_ws
#   {prefix}:{tid}:fepochs     HASH -> {path} -> int epoch
#   {prefix}:{tid}:finflight   HASH -> {path} -> int in-flight write count
#   {prefix}:{tid}:entries     HASH -> {cache_key} -> JSON CachedPayload

_LUA_GET = """
local meta_key = KEYS[1]
local fepochs_key = KEYS[2]
local finflight_key = KEYS[3]
local entries_key = KEYS[4]

local cache_key = ARGV[1]
local kind = ARGV[2]
local target_path = ARGV[3]
local now_ts = tonumber(ARGV[4])

if kind == 'file' or kind == 'scan' then
    local inflight_ws = tonumber(redis.call('HGET', meta_key, 'inflight_ws') or '0')
    if inflight_ws > 0 then
        return nil
    end
    if kind == 'file' and target_path ~= '' then
        local inflight_f = tonumber(redis.call('HGET', finflight_key, target_path) or '0')
        if inflight_f > 0 then
            return nil
        end
    end
end

local raw = redis.call('HGET', entries_key, cache_key)
if not raw then
    return nil
end

local ok, entry = pcall(cjson.decode, raw)
if not ok or type(entry) ~= 'table' then
    redis.call('HDEL', entries_key, cache_key)
    return nil
end

if entry['ttl_seconds'] ~= nil and entry['ttl_seconds'] ~= cjson.null then
    local created = tonumber(entry['created_at'] or '0')
    local ttl = tonumber(entry['ttl_seconds'])
    if (now_ts - created) > ttl then
        redis.call('HDEL', entries_key, cache_key)
        return nil
    end
end

local cur_ws = tonumber(redis.call('HGET', meta_key, 'workspace_epoch') or '0')
if kind == 'file' then
    local cur_fe = tonumber(redis.call('HGET', fepochs_key, target_path) or '0')
    if tonumber(entry['file_epoch'] or '-1') ~= cur_fe or tonumber(entry['workspace_epoch'] or '-1') ~= cur_ws then
        redis.call('HDEL', entries_key, cache_key)
        return nil
    end
elseif kind == 'scan' then
    if tonumber(entry['workspace_epoch'] or '-1') ~= cur_ws then
        redis.call('HDEL', entries_key, cache_key)
        return nil
    end
end

return raw
"""

_LUA_PUT = """
local meta_key = KEYS[1]
local fepochs_key = KEYS[2]
local finflight_key = KEYS[3]
local entries_key = KEYS[4]

local cache_key = ARGV[1]
local kind = ARGV[2]
local target_path = ARGV[3]
local captured_fe = tonumber(ARGV[4])
local captured_ws = tonumber(ARGV[5])
local payload_json = ARGV[6]
local key_ttl = tonumber(ARGV[7])

if kind == 'file' or kind == 'scan' then
    local inflight_ws = tonumber(redis.call('HGET', meta_key, 'inflight_ws') or '0')
    if inflight_ws > 0 then
        return 0
    end
    if kind == 'file' and target_path ~= '' then
        local inflight_f = tonumber(redis.call('HGET', finflight_key, target_path) or '0')
        if inflight_f > 0 then
            return 0
        end
    end
end

local cur_ws = tonumber(redis.call('HGET', meta_key, 'workspace_epoch') or '0')
if kind == 'file' then
    local cur_fe = tonumber(redis.call('HGET', fepochs_key, target_path) or '0')
    if cur_fe ~= captured_fe or cur_ws ~= captured_ws then
        return 0
    end
elseif kind == 'scan' then
    if cur_ws ~= captured_ws then
        return 0
    end
end

redis.call('HSET', entries_key, cache_key, payload_json)
if key_ttl and key_ttl > 0 then
    redis.call('EXPIRE', entries_key, key_ttl)
    redis.call('EXPIRE', meta_key, key_ttl)
    redis.call('EXPIRE', fepochs_key, key_ttl)
    redis.call('EXPIRE', finflight_key, key_ttl)
end
return 1
"""

_LUA_BEGIN_FILE_WRITE = """
local meta_key = KEYS[1]
local fepochs_key = KEYS[2]
local finflight_key = KEYS[3]
local target_path = ARGV[1]
local key_ttl = tonumber(ARGV[2])

if target_path ~= '' then
    redis.call('HINCRBY', finflight_key, target_path, 1)
    redis.call('HINCRBY', fepochs_key, target_path, 1)
end
redis.call('HINCRBY', meta_key, 'workspace_epoch', 1)
if key_ttl and key_ttl > 0 then
    redis.call('EXPIRE', meta_key, key_ttl)
    redis.call('EXPIRE', fepochs_key, key_ttl)
    redis.call('EXPIRE', finflight_key, key_ttl)
end
return 1
"""

_LUA_END_FILE_WRITE = """
local meta_key = KEYS[1]
local fepochs_key = KEYS[2]
local finflight_key = KEYS[3]
local target_path = ARGV[1]

if target_path ~= '' then
    local cur = tonumber(redis.call('HGET', finflight_key, target_path) or '0')
    if cur <= 1 then
        redis.call('HDEL', finflight_key, target_path)
    else
        redis.call('HSET', finflight_key, target_path, cur - 1)
    end
    redis.call('HINCRBY', fepochs_key, target_path, 1)
end
redis.call('HINCRBY', meta_key, 'workspace_epoch', 1)
return 1
"""

_LUA_BEGIN_WS_WRITE = """
local meta_key = KEYS[1]
local key_ttl = tonumber(ARGV[1])
redis.call('HINCRBY', meta_key, 'inflight_ws', 1)
redis.call('HINCRBY', meta_key, 'workspace_epoch', 1)
if key_ttl and key_ttl > 0 then
    redis.call('EXPIRE', meta_key, key_ttl)
end
return 1
"""

_LUA_END_WS_WRITE = """
local meta_key = KEYS[1]
local cur = tonumber(redis.call('HGET', meta_key, 'inflight_ws') or '0')
if cur <= 1 then
    redis.call('HSET', meta_key, 'inflight_ws', 0)
else
    redis.call('HSET', meta_key, 'inflight_ws', cur - 1)
end
redis.call('HINCRBY', meta_key, 'workspace_epoch', 1)
return 1
"""

_LUA_CAPTURE_EPOCHS = """
local meta_key = KEYS[1]
local fepochs_key = KEYS[2]
local target_path = ARGV[1]
local ws = tonumber(redis.call('HGET', meta_key, 'workspace_epoch') or '0')
local fe = 0
if target_path ~= '' then
    fe = tonumber(redis.call('HGET', fepochs_key, target_path) or '0')
end
return {fe, ws}
"""


class RedisToolResultCacheBackend:
    """Atomic Lua-backed Redis backend for cross-worker tool result caching.

    Accepts either *redis_url* (lazily constructing ``redis.Redis.from_url``)
    or a pre-built *client* (used by tests and custom connection pools).
    All operations fail open on transport errors so Redis instability never
    breaks tool execution.
    """

    is_remote: bool = True

    def __init__(
        self,
        *,
        redis_url: str | None = None,
        client: Any = None,
        key_prefix: str = "deerflow:tool_cache",
        key_ttl_seconds: int = 3600,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if client is None and not redis_url:
            raise ValueError("RedisToolResultCacheBackend requires either redis_url or client")
        self._redis_url = redis_url
        self._client = client
        self._key_prefix = key_prefix.rstrip(":")
        self._key_ttl_seconds = max(60, int(key_ttl_seconds))
        self._clock = clock or time.time

    def _get_client(self) -> Any:
        if self._client is None:
            import redis

            self._client = redis.Redis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
            )
        return self._client

    def _keys(self, thread_id: str) -> tuple[str, str, str, str]:
        base = f"{self._key_prefix}:{thread_id}"
        return (
            f"{base}:meta",
            f"{base}:fepochs",
            f"{base}:finflight",
            f"{base}:entries",
        )

    def capture_epochs(self, thread_id: str, *, target_path: str | None) -> tuple[int, int]:
        meta_key, fepochs_key, _, _ = self._keys(thread_id)
        try:
            client = self._get_client()
            if hasattr(client, "eval"):
                res = client.eval(_LUA_CAPTURE_EPOCHS, 2, meta_key, fepochs_key, target_path or "")
                if isinstance(res, (list, tuple)) and len(res) == 2:
                    return int(res[0] or 0), int(res[1] or 0)
            ws = int(client.hget(meta_key, "workspace_epoch") or 0)
            fe = int(client.hget(fepochs_key, target_path or "") or 0) if target_path else 0
            return fe, ws
        except Exception:
            logger.warning("Redis tool cache capture_epochs failed (failing open)", exc_info=True)
            return 0, 0

    def get(
        self,
        thread_id: str,
        key: str,
        *,
        kind: str,
        target_path: str | None,
        now: float,
    ) -> CachedPayload | None:
        keys = self._keys(thread_id)
        try:
            raw = self._get_client().eval(
                _LUA_GET,
                4,
                *keys,
                key,
                kind,
                target_path or "",
                str(now),
            )
            if not raw:
                return None
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            data = json.loads(raw)
            return CachedPayload(
                content=data.get("content"),
                additional_kwargs=dict(data.get("additional_kwargs") or {}),
                created_at=float(data.get("created_at", 0.0)),
                ttl_seconds=float(data["ttl_seconds"]) if data.get("ttl_seconds") is not None else None,
                kind=str(data.get("kind", kind)),
                target_path=data.get("target_path"),
                file_epoch=int(data.get("file_epoch", 0)),
                workspace_epoch=int(data.get("workspace_epoch", 0)),
            )
        except Exception:
            logger.warning("Redis tool cache get failed (failing open)", exc_info=True)
            return None

    def put(
        self,
        thread_id: str,
        key: str,
        payload: CachedPayload,
        *,
        max_entries_per_thread: int,
    ) -> bool:
        del max_entries_per_thread  # TTL bounds Redis hash memory cleanly per thread.
        keys = self._keys(thread_id)
        try:
            serialized = json.dumps(
                {
                    "content": payload.content,
                    "additional_kwargs": payload.additional_kwargs,
                    "created_at": payload.created_at,
                    "ttl_seconds": payload.ttl_seconds,
                    "kind": payload.kind,
                    "target_path": payload.target_path,
                    "file_epoch": payload.file_epoch,
                    "workspace_epoch": payload.workspace_epoch,
                },
                ensure_ascii=False,
                default=str,
            )
            written = self._get_client().eval(
                _LUA_PUT,
                4,
                *keys,
                key,
                payload.kind,
                payload.target_path or "",
                str(payload.file_epoch),
                str(payload.workspace_epoch),
                serialized,
                str(self._key_ttl_seconds),
            )
            return bool(written)
        except Exception:
            logger.warning("Redis tool cache put failed (failing open)", exc_info=True)
            return False

    def begin_file_write(self, thread_id: str, path: str | None) -> None:
        meta_key, fepochs_key, finflight_key, _ = self._keys(thread_id)
        try:
            self._get_client().eval(_LUA_BEGIN_FILE_WRITE, 3, meta_key, fepochs_key, finflight_key, path or "", str(self._key_ttl_seconds))
        except Exception:
            logger.warning("Redis tool cache begin_file_write failed (failing open)", exc_info=True)

    def end_file_write(self, thread_id: str, path: str | None) -> None:
        meta_key, fepochs_key, finflight_key, _ = self._keys(thread_id)
        try:
            self._get_client().eval(_LUA_END_FILE_WRITE, 3, meta_key, fepochs_key, finflight_key, path or "")
        except Exception:
            logger.warning("Redis tool cache end_file_write failed (failing open)", exc_info=True)

    def begin_workspace_write(self, thread_id: str) -> None:
        meta_key, _, _, _ = self._keys(thread_id)
        try:
            self._get_client().eval(_LUA_BEGIN_WS_WRITE, 1, meta_key, str(self._key_ttl_seconds))
        except Exception:
            logger.warning("Redis tool cache begin_workspace_write failed (failing open)", exc_info=True)

    def end_workspace_write(self, thread_id: str) -> None:
        meta_key, _, _, _ = self._keys(thread_id)
        try:
            self._get_client().eval(_LUA_END_WS_WRITE, 1, meta_key)
        except Exception:
            logger.warning("Redis tool cache end_workspace_write failed (failing open)", exc_info=True)

    def invalidate_file(self, thread_id: str, path: str | None) -> None:
        meta_key, fepochs_key, _, _ = self._keys(thread_id)
        try:
            client = self._get_client()
            if path:
                client.hincrby(fepochs_key, path, 1)
            client.hincrby(meta_key, "workspace_epoch", 1)
        except Exception:
            logger.warning("Redis tool cache invalidate_file failed (failing open)", exc_info=True)

    def invalidate_workspace(self, thread_id: str) -> None:
        meta_key, _, _, _ = self._keys(thread_id)
        try:
            self._get_client().hincrby(meta_key, "workspace_epoch", 1)
        except Exception:
            logger.warning("Redis tool cache invalidate_workspace failed (failing open)", exc_info=True)

    def reset(self, thread_id: str | None = None) -> None:
        if thread_id is None:
            return
        try:
            self._get_client().delete(*self._keys(thread_id))
        except Exception:
            logger.warning("Redis tool cache reset failed (failing open)", exc_info=True)
