"""Thread-scoped read-only tool result cache with write-invalidation safety.

Avoids duplicate network/sandbox I/O when the lead agent and parallel subagents
on the same ``thread_id`` issue identical (or normalized-equivalent) read-only
tool calls (``web_search``, ``web_fetch``, ``read_file``, ``grep``, ``glob``,
``ls``).

Design invariants (matching ``agents/middlewares/AGENTS.md``):
- Never bypasses authorization or guardrails: placed AFTER authz/guardrails/
  read-before-write checks and BEFORE ``ToolErrorHandlingMiddleware`` so denied
  calls never hit cache and exceptions/errors are never cached.
- Strict write invalidation: ``write_file`` / ``str_replace`` bump the target
  path's generation counter and the thread's workspace epoch; ``bash`` /
  ``bash_tool`` conservatively invalidate all file-read caches for the thread.
- Concurrent singleflight coalescing: simultaneous identical read-only calls on
  the same ``thread_id`` share one in-flight execution (sync ``threading.Event``
  and async ``asyncio.Future``) while automatically bypassing coalescing whenever
  a conflicting write barrier is active or an epoch advances mid-flight.
- Zero blocking I/O: purely in-memory, thread-safe with bounded LRU maps.
- Stamped transforms: cache hits copy the stored ``ToolMessage`` with the
  caller's ``tool_call_id`` and record a ``cached_result`` (or
  ``singleflight_coalesced``) transform entry via ``append_tool_transform``.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import posixpath
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, override
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from deerflow.agents.middlewares.tool_result_cache_backend import (
    CachedPayload,
    RedisToolResultCacheBackend,
    ToolResultCacheBackend,
)
from deerflow.agents.middlewares.tool_result_meta import TOOL_META_KEY
from deerflow.agents.middlewares.tool_transform_meta import append_tool_transform
from deerflow.config.tool_result_cache_config import ToolResultCacheConfig

logger = logging.getLogger(__name__)

_WEB_READ_TOOLS = frozenset({"web_search", "web_fetch"})
_FILE_READ_TOOLS = frozenset({"read_file", "read_file_tool"})
_WORKSPACE_SCAN_TOOLS = frozenset({"grep", "glob", "ls"})
_FILE_WRITE_TOOLS = frozenset({"write_file", "str_replace"})
_WORKSPACE_MUTATING_TOOLS = frozenset({"bash", "bash_tool"})
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class ToolCacheStats:
    """Snapshot of cache performance counters."""

    hits: int
    misses: int
    invalidations: int
    bypasses: int
    coalesced_hits: int = 0

    @property
    def total_lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        total = self.total_lookups
        return (self.hits / total) if total > 0 else 0.0


@dataclass(slots=True)
class _CacheEntry:
    content: Any
    additional_kwargs: dict[str, Any]
    created_at: float
    ttl_seconds: float | None
    kind: str  # "web" | "file" | "scan"
    target_path: str | None
    file_epoch: int
    workspace_epoch: int


class _ThreadCacheBucket:
    __slots__ = (
        "entries",
        "file_epochs",
        "workspace_epoch",
        "in_flight_file_writes",
        "in_flight_workspace_writes",
        "hits",
        "misses",
        "invalidations",
        "bypasses",
        "coalesced_hits",
    )

    def __init__(self) -> None:
        self.entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self.file_epochs: dict[str, int] = {}
        self.workspace_epoch: int = 0
        self.in_flight_file_writes: dict[str, int] = {}
        self.in_flight_workspace_writes: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.invalidations: int = 0
        self.bypasses: int = 0
        self.coalesced_hits: int = 0


@dataclass(slots=True)
class _SyncFlight:
    """In-flight singleflight coordinator for concurrent synchronous callers."""

    event: threading.Event
    bucket: _ThreadCacheBucket
    kind: str
    target_path: str | None
    file_epoch: int
    workspace_epoch: int
    entry: _CacheEntry | None = None
    aborted: bool = False


@dataclass(slots=True)
class _AsyncFlight:
    """In-flight singleflight coordinator for concurrent async callers on one loop."""

    future: asyncio.Future[None]
    bucket: _ThreadCacheBucket
    kind: str
    target_path: str | None
    file_epoch: int
    workspace_epoch: int
    entry: _CacheEntry | None = None
    aborted: bool = False


def _normalize_url(raw_url: str) -> str:
    """Canonicalize URL (lowercase scheme/host, strip trailing slash & fragment, sort query)."""
    url = raw_url.strip()
    try:
        parsed = urlsplit(url)
    except ValueError:
        return url
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"
    query = urlencode(sorted(parse_qsl(parsed.query, keep_blank_values=True)))
    return urlunsplit((scheme, netloc, path, query, ""))


def _normalize_path(raw_path: object) -> str | None:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    return posixpath.normpath(raw_path.strip().replace("\\", "/"))


def _normalize_args(tool_name: str, raw_args: object) -> tuple[dict[str, Any], str | None]:
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            args = parsed if isinstance(parsed, dict) else {"_raw": raw_args}
        except (ValueError, TypeError):
            args = {"_raw": raw_args}
    elif isinstance(raw_args, dict):
        args = dict(raw_args)
    else:
        args = {}

    # Strip UI narration metadata that does not affect tool semantics
    if tool_name in {"ls", "glob", "grep", "bash", "bash_tool"}:
        args.pop("description", None)

    target_path: str | None = None
    if tool_name == "web_search":
        q = args.get("query")
        if isinstance(q, str):
            args["query"] = _WHITESPACE_RE.sub(" ", q.strip()).lower()
    elif tool_name == "web_fetch":
        url = args.get("url")
        if isinstance(url, str):
            args["url"] = _normalize_url(url)
    elif tool_name in _FILE_READ_TOOLS:
        target_path = _normalize_path(args.get("path"))
        if target_path is not None:
            args["path"] = target_path
        # Normalize default start_line=1 / omitted end_line consistently
        start = args.get("start_line")
        end = args.get("end_line")
        if start is None:
            args["start_line"] = 1
        if end is None:
            args["end_line"] = None
    elif tool_name in _WORKSPACE_SCAN_TOOLS:
        target_path = _normalize_path(args.get("path"))
        if target_path is not None:
            args["path"] = target_path

    return args, target_path


def _cache_key(tool_name: str, normalized_args: dict[str, Any]) -> str | None:
    try:
        blob = json.dumps({"tool": tool_name, "args": normalized_args}, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError, RecursionError):
        return None
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def _is_cacheable_result(result: ToolMessage | Command, *, max_entry_chars: int) -> bool:
    if not isinstance(result, ToolMessage):
        return False
    if getattr(result, "status", "success") != "success":
        return False
    kwargs = result.additional_kwargs if isinstance(result.additional_kwargs, dict) else {}
    meta = kwargs.get(TOOL_META_KEY)
    if isinstance(meta, dict) and meta.get("status") not in (None, "success"):
        return False
    if isinstance(result.content, str):
        if len(result.content) > max_entry_chars:
            return False
    else:
        try:
            rendered = json.dumps(result.content, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return False
        if len(rendered) > max_entry_chars:
            return False
    return True


class ToolResultCacheStore:
    """Thread-safe shared store allowing lead and subagents on the same thread to share cache."""

    def __init__(
        self,
        *,
        max_entries_per_thread: int = 128,
        max_tracked_threads: int = 100,
        clock: Callable[[], float] | None = None,
        backend: ToolResultCacheBackend | None = None,
    ) -> None:
        self._max_entries = max(1, max_entries_per_thread)
        self._max_threads = max(1, max_tracked_threads)
        self._backend = backend
        if clock is not None:
            self._clock = clock
        elif backend is not None and backend.is_remote:
            # Distributed backends compare timestamps across OS processes/hosts;
            # wall-clock epoch seconds avoid per-host monotonic origin drift.
            self._clock = time.time
        else:
            self._clock = time.monotonic
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, _ThreadCacheBucket] = OrderedDict()
        self._sync_flights: dict[tuple[str, str], _SyncFlight] = {}
        self._async_flights: dict[tuple[int, str, str], _AsyncFlight] = {}

    @property
    def is_remote_backend(self) -> bool:
        return bool(self._backend is not None and self._backend.is_remote)

    def _bucket_locked(self, thread_id: str) -> _ThreadCacheBucket:
        bucket = self._buckets.get(thread_id)
        if bucket is not None:
            self._buckets.move_to_end(thread_id)
            return bucket
        bucket = _ThreadCacheBucket()
        self._buckets[thread_id] = bucket
        while len(self._buckets) > self._max_threads:
            self._buckets.popitem(last=False)
        return bucket

    def _lookup_entry_locked(
        self,
        bucket: _ThreadCacheBucket,
        key: str,
        *,
        kind: str,
        target_path: str | None,
        now: float,
    ) -> _CacheEntry | None:
        if kind in {"file", "scan"} and self._has_conflicting_write_locked(bucket, kind=kind, target_path=target_path):
            return None

        entry = bucket.entries.get(key)
        if entry is None:
            return None

        if entry.ttl_seconds is not None and (now - entry.created_at) > entry.ttl_seconds:
            bucket.entries.pop(key, None)
            return None

        if kind == "file":
            current_file_epoch = bucket.file_epochs.get(target_path or "", 0)
            if entry.file_epoch != current_file_epoch or entry.workspace_epoch != bucket.workspace_epoch:
                bucket.entries.pop(key, None)
                return None
        elif kind == "scan":
            if entry.workspace_epoch != bucket.workspace_epoch:
                bucket.entries.pop(key, None)
                return None

        bucket.entries.move_to_end(key)
        return entry

    def get(
        self,
        thread_id: str,
        key: str,
        *,
        kind: str,
        target_path: str | None,
    ) -> _CacheEntry | None:
        now = self._clock()
        if self._backend is not None:
            remote = self._backend.get(thread_id, key, kind=kind, target_path=target_path, now=now)
            with self._lock:
                bucket = self._bucket_locked(thread_id)
                if remote is None:
                    bucket.misses += 1
                    return None
                bucket.hits += 1
            return _CacheEntry(
                content=copy.deepcopy(remote.content),
                additional_kwargs=copy.deepcopy(remote.additional_kwargs),
                created_at=remote.created_at,
                ttl_seconds=remote.ttl_seconds,
                kind=remote.kind,
                target_path=remote.target_path,
                file_epoch=remote.file_epoch,
                workspace_epoch=remote.workspace_epoch,
            )

        with self._lock:
            bucket = self._bucket_locked(thread_id)
            entry = self._lookup_entry_locked(bucket, key, kind=kind, target_path=target_path, now=now)
            if entry is None:
                bucket.misses += 1
                return None
            bucket.hits += 1
            return entry

    def _is_flight_fresh_locked(self, bucket: _ThreadCacheBucket, flight: _SyncFlight | _AsyncFlight) -> bool:
        if flight.bucket is not bucket or flight.aborted:
            return False
        if flight.kind in {"file", "scan"}:
            if self._has_conflicting_write_locked(bucket, kind=flight.kind, target_path=flight.target_path):
                return False
            if flight.kind == "file":
                if bucket.file_epochs.get(flight.target_path or "", 0) != flight.file_epoch or bucket.workspace_epoch != flight.workspace_epoch:
                    return False
            elif flight.kind == "scan":
                if bucket.workspace_epoch != flight.workspace_epoch:
                    return False
        return True

    def acquire_sync_flight(
        self,
        thread_id: str,
        key: str,
        *,
        kind: str,
        target_path: str | None,
    ) -> tuple[str, _CacheEntry | None, _SyncFlight | None]:
        """Atomically check cache or join/start a synchronous singleflight slot."""
        now = self._clock()
        with self._lock:
            bucket = self._bucket_locked(thread_id)
            entry = self._lookup_entry_locked(bucket, key, kind=kind, target_path=target_path, now=now)
            if entry is not None:
                bucket.hits += 1
                return "hit", entry, None

            if kind in {"file", "scan"} and self._has_conflicting_write_locked(bucket, kind=kind, target_path=target_path):
                bucket.misses += 1
                return "bypass", None, None

            flight_key = (thread_id, key)
            existing = self._sync_flights.get(flight_key)
            if existing is not None:
                return "wait", None, existing

            flight = _SyncFlight(
                event=threading.Event(),
                bucket=bucket,
                kind=kind,
                target_path=target_path,
                file_epoch=bucket.file_epochs.get(target_path or "", 0),
                workspace_epoch=bucket.workspace_epoch,
            )
            self._sync_flights[flight_key] = flight
            bucket.misses += 1
            return "leader", None, flight

    def complete_sync_flight(
        self,
        thread_id: str,
        key: str,
        flight: _SyncFlight,
        *,
        entry: _CacheEntry | None,
    ) -> None:
        """Publish leader outcome to waiters and release the synchronous flight slot."""
        with self._lock:
            flight_key = (thread_id, key)
            if self._sync_flights.get(flight_key) is flight:
                self._sync_flights.pop(flight_key, None)
            bucket = self._buckets.get(thread_id)
            if entry is not None and bucket is not None and self._is_flight_fresh_locked(bucket, flight):
                flight.entry = entry
            else:
                flight.entry = None
                flight.aborted = True
            flight.event.set()

    def acquire_async_flight(
        self,
        loop: asyncio.AbstractEventLoop,
        thread_id: str,
        key: str,
        *,
        kind: str,
        target_path: str | None,
    ) -> tuple[str, _CacheEntry | None, _AsyncFlight | None]:
        """Atomically check cache or join/start an event-loop-scoped async singleflight slot."""
        now = self._clock()
        loop_id = id(loop)
        with self._lock:
            bucket = self._bucket_locked(thread_id)
            entry = self._lookup_entry_locked(bucket, key, kind=kind, target_path=target_path, now=now)
            if entry is not None:
                bucket.hits += 1
                return "hit", entry, None

            if kind in {"file", "scan"} and self._has_conflicting_write_locked(bucket, kind=kind, target_path=target_path):
                bucket.misses += 1
                return "bypass", None, None

            flight_key = (loop_id, thread_id, key)
            existing = self._async_flights.get(flight_key)
            if existing is not None:
                return "wait", None, existing

            flight = _AsyncFlight(
                future=loop.create_future(),
                bucket=bucket,
                kind=kind,
                target_path=target_path,
                file_epoch=bucket.file_epochs.get(target_path or "", 0),
                workspace_epoch=bucket.workspace_epoch,
            )
            self._async_flights[flight_key] = flight
            bucket.misses += 1
            return "leader", None, flight

    def complete_async_flight(
        self,
        loop: asyncio.AbstractEventLoop,
        thread_id: str,
        key: str,
        flight: _AsyncFlight,
        *,
        entry: _CacheEntry | None,
    ) -> None:
        """Publish leader outcome to async waiters and resolve the shared future."""
        with self._lock:
            flight_key = (id(loop), thread_id, key)
            if self._async_flights.get(flight_key) is flight:
                self._async_flights.pop(flight_key, None)
            bucket = self._buckets.get(thread_id)
            if entry is not None and bucket is not None and self._is_flight_fresh_locked(bucket, flight):
                flight.entry = entry
            else:
                flight.entry = None
                flight.aborted = True
            future = flight.future
        if not future.done():
            future.set_result(None)

    def consume_flight_result(
        self,
        thread_id: str,
        flight: _SyncFlight | _AsyncFlight,
    ) -> _CacheEntry | None:
        """Validate and consume a finished singleflight leader's entry for a waiter."""
        with self._lock:
            bucket = self._bucket_locked(thread_id)
            if flight.entry is not None and self._is_flight_fresh_locked(bucket, flight):
                bucket.hits += 1
                bucket.coalesced_hits += 1
                return flight.entry
            bucket.misses += 1
            return None

    @staticmethod
    def _has_conflicting_write_locked(bucket: _ThreadCacheBucket, *, kind: str, target_path: str | None) -> bool:
        if bucket.in_flight_workspace_writes > 0:
            return True
        if kind == "scan" and any(v > 0 for v in bucket.in_flight_file_writes.values()):
            return True
        if kind == "file":
            if bucket.in_flight_file_writes.get("*", 0) > 0:
                return True
            if target_path and bucket.in_flight_file_writes.get(target_path, 0) > 0:
                return True
        return False

    def put(
        self,
        thread_id: str,
        key: str,
        *,
        content: Any,
        additional_kwargs: dict[str, Any],
        ttl_seconds: float | None,
        kind: str,
        target_path: str | None,
        captured_file_epoch: int,
        captured_workspace_epoch: int,
    ) -> _CacheEntry | None:
        now = self._clock()
        if self._backend is not None:
            payload = CachedPayload(
                content=copy.deepcopy(content),
                additional_kwargs=copy.deepcopy(additional_kwargs),
                created_at=now,
                ttl_seconds=ttl_seconds,
                kind=kind,
                target_path=target_path,
                file_epoch=captured_file_epoch,
                workspace_epoch=captured_workspace_epoch,
            )
            written = self._backend.put(thread_id, key, payload, max_entries_per_thread=self._max_entries)
            if not written:
                return None
            return _CacheEntry(
                content=copy.deepcopy(payload.content),
                additional_kwargs=copy.deepcopy(payload.additional_kwargs),
                created_at=payload.created_at,
                ttl_seconds=payload.ttl_seconds,
                kind=payload.kind,
                target_path=payload.target_path,
                file_epoch=payload.file_epoch,
                workspace_epoch=payload.workspace_epoch,
            )

        with self._lock:
            bucket = self._bucket_locked(thread_id)
            # Reject stale writes if a concurrent mutation is in flight or happened while the tool ran.
            if kind in {"file", "scan"} and self._has_conflicting_write_locked(bucket, kind=kind, target_path=target_path):
                return None
            if kind == "file":
                if bucket.file_epochs.get(target_path or "", 0) != captured_file_epoch or bucket.workspace_epoch != captured_workspace_epoch:
                    return None
            elif kind == "scan":
                if bucket.workspace_epoch != captured_workspace_epoch:
                    return None

            entry = _CacheEntry(
                content=copy.deepcopy(content),
                additional_kwargs=copy.deepcopy(additional_kwargs),
                created_at=now,
                ttl_seconds=ttl_seconds,
                kind=kind,
                target_path=target_path,
                file_epoch=captured_file_epoch,
                workspace_epoch=captured_workspace_epoch,
            )
            bucket.entries[key] = entry
            bucket.entries.move_to_end(key)
            while len(bucket.entries) > self._max_entries:
                bucket.entries.popitem(last=False)
            return entry

    def snapshot_epochs(self, thread_id: str, target_path: str | None) -> tuple[int, int]:
        if self._backend is not None:
            return self._backend.capture_epochs(thread_id, target_path=target_path)
        with self._lock:
            bucket = self._bucket_locked(thread_id)
            return bucket.file_epochs.get(target_path or "", 0), bucket.workspace_epoch

    def _invalidate_file_locked(self, bucket: _ThreadCacheBucket, path: str | None) -> None:
        if path:
            bucket.file_epochs[path] = bucket.file_epochs.get(path, 0) + 1
        else:
            bucket.workspace_epoch += 1
        to_drop = [k for k, entry in bucket.entries.items() if entry.kind == "scan" or (entry.kind == "file" and (path is None or entry.target_path == path))]
        for k in to_drop:
            bucket.entries.pop(k, None)
        bucket.invalidations += 1

    def _invalidate_workspace_locked(self, bucket: _ThreadCacheBucket) -> None:
        bucket.workspace_epoch += 1
        to_drop = [k for k, entry in bucket.entries.items() if entry.kind in {"file", "scan"}]
        for k in to_drop:
            bucket.entries.pop(k, None)
        bucket.invalidations += 1

    def begin_file_write(self, thread_id: str, path: str | None) -> None:
        """Pre-invalidate *path* and register an in-flight write barrier before mutation runs."""
        slot = path or "*"
        with self._lock:
            bucket = self._bucket_locked(thread_id)
            bucket.in_flight_file_writes[slot] = bucket.in_flight_file_writes.get(slot, 0) + 1
            self._invalidate_file_locked(bucket, path)
        if self._backend is not None:
            self._backend.begin_file_write(thread_id, path)

    def end_file_write(self, thread_id: str, path: str | None) -> None:
        """Post-invalidate *path* and release the in-flight write barrier after mutation completes."""
        slot = path or "*"
        with self._lock:
            bucket = self._bucket_locked(thread_id)
            remaining = bucket.in_flight_file_writes.get(slot, 0) - 1
            if remaining > 0:
                bucket.in_flight_file_writes[slot] = remaining
            else:
                bucket.in_flight_file_writes.pop(slot, None)
            self._invalidate_file_locked(bucket, path)
        if self._backend is not None:
            self._backend.end_file_write(thread_id, path)

    def begin_workspace_write(self, thread_id: str) -> None:
        """Pre-invalidate workspace caches and register an in-flight workspace mutation barrier."""
        with self._lock:
            bucket = self._bucket_locked(thread_id)
            bucket.in_flight_workspace_writes += 1
            self._invalidate_workspace_locked(bucket)
        if self._backend is not None:
            self._backend.begin_workspace_write(thread_id)

    def end_workspace_write(self, thread_id: str) -> None:
        """Post-invalidate workspace caches and release the workspace mutation barrier."""
        with self._lock:
            bucket = self._bucket_locked(thread_id)
            bucket.in_flight_workspace_writes = max(0, bucket.in_flight_workspace_writes - 1)
            self._invalidate_workspace_locked(bucket)
        if self._backend is not None:
            self._backend.end_workspace_write(thread_id)

    def invalidate_file(self, thread_id: str, path: str | None) -> None:
        """Invalidate cached reads for *path* and all workspace scan caches."""
        with self._lock:
            bucket = self._bucket_locked(thread_id)
            self._invalidate_file_locked(bucket, path)
        if self._backend is not None:
            self._backend.invalidate_file(thread_id, path)

    def invalidate_workspace(self, thread_id: str) -> None:
        """Conservatively invalidate ALL file-read and scan caches on *thread_id*."""
        with self._lock:
            bucket = self._bucket_locked(thread_id)
            self._invalidate_workspace_locked(bucket)
        if self._backend is not None:
            self._backend.invalidate_workspace(thread_id)

    def record_bypass(self, thread_id: str) -> None:
        with self._lock:
            bucket = self._bucket_locked(thread_id)
            bucket.bypasses += 1

    def get_stats(self, thread_id: str | None = None) -> ToolCacheStats:
        with self._lock:
            if thread_id is not None:
                bucket = self._buckets.get(thread_id)
                if bucket is None:
                    return ToolCacheStats(0, 0, 0, 0, 0)
                return ToolCacheStats(bucket.hits, bucket.misses, bucket.invalidations, bucket.bypasses, bucket.coalesced_hits)
            return ToolCacheStats(
                hits=sum(b.hits for b in self._buckets.values()),
                misses=sum(b.misses for b in self._buckets.values()),
                invalidations=sum(b.invalidations for b in self._buckets.values()),
                bypasses=sum(b.bypasses for b in self._buckets.values()),
                coalesced_hits=sum(b.coalesced_hits for b in self._buckets.values()),
            )

    def reset(self, thread_id: str | None = None) -> None:
        with self._lock:
            if thread_id is not None:
                self._buckets.pop(thread_id, None)
            else:
                self._buckets.clear()
        if self._backend is not None:
            self._backend.reset(thread_id=thread_id)


def _build_cache_backend(config: ToolResultCacheConfig, *, clock: Callable[[], float] | None = None) -> ToolResultCacheBackend | None:
    if config.backend == "redis":
        return RedisToolResultCacheBackend(
            redis_url=config.redis_url,
            key_prefix=config.redis_key_prefix,
            clock=clock,
        )
    return None


_SHARED_STORE_LOCK = threading.Lock()
_SHARED_STORE: ToolResultCacheStore | None = None


def get_shared_tool_result_cache_store(config: ToolResultCacheConfig | None = None) -> ToolResultCacheStore:
    """Return the process-wide thread-keyed store shared by lead and subagent runs."""
    global _SHARED_STORE
    with _SHARED_STORE_LOCK:
        if _SHARED_STORE is None:
            cfg = config or ToolResultCacheConfig()
            _SHARED_STORE = ToolResultCacheStore(
                max_entries_per_thread=cfg.max_entries_per_thread,
                max_tracked_threads=cfg.max_tracked_threads,
                backend=_build_cache_backend(cfg),
            )
        return _SHARED_STORE


def peek_shared_tool_result_cache_store() -> ToolResultCacheStore | None:
    """Return the shared tool-result cache store if initialized, without allocating one."""
    with _SHARED_STORE_LOCK:
        return _SHARED_STORE


def reset_shared_tool_result_cache_store(thread_id: str | None = None) -> None:
    """Reset one thread or all tracked threads in the shared tool-result cache store."""
    store = peek_shared_tool_result_cache_store()
    if store is not None:
        store.reset(thread_id=thread_id)


class ToolResultCacheMiddleware(AgentMiddleware[AgentState]):
    """Thread-scoped cache for idempotent read-only tools with write invalidation."""

    def __init__(
        self,
        config: ToolResultCacheConfig | None = None,
        *,
        store: ToolResultCacheStore | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        super().__init__()
        self._config = config or ToolResultCacheConfig(enabled=True)
        self._store = store or ToolResultCacheStore(
            max_entries_per_thread=self._config.max_entries_per_thread,
            max_tracked_threads=self._config.max_tracked_threads,
            clock=clock,
            backend=_build_cache_backend(self._config, clock=clock),
        )
        self._vcr_lock = threading.Lock()
        self._vcr_entries: dict[str, dict[str, Any]] = {}
        if self._config.vcr_mode == "replay" and self._config.vcr_cassette_path:
            self._load_vcr_cassette(Path(self._config.vcr_cassette_path))

    def _load_vcr_cassette(self, path: Path) -> None:
        if not path.is_file():
            return
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = raw.get("entries") if isinstance(raw, dict) else None
        if isinstance(entries, dict):
            with self._vcr_lock:
                self._vcr_entries = {str(k): dict(v) for k, v in entries.items() if isinstance(v, dict)}

    def _record_vcr_entry(self, key: str, *, tool_name: str, norm_args: dict[str, Any], result: ToolMessage) -> None:
        if self._config.vcr_mode != "record":
            return
        with self._vcr_lock:
            self._vcr_entries[key] = {
                "tool": tool_name,
                "args": copy.deepcopy(norm_args),
                "content": copy.deepcopy(result.content),
                "additional_kwargs": copy.deepcopy(dict(result.additional_kwargs or {})),
            }

    def _lookup_vcr_replay(self, key: str, *, tool_name: str, tool_call_id: str) -> ToolMessage | None:
        if self._config.vcr_mode != "replay":
            return None
        with self._vcr_lock:
            entry = self._vcr_entries.get(key)
        if entry is None:
            return None
        kwargs = copy.deepcopy(entry.get("additional_kwargs") or {})
        append_tool_transform(kwargs, "vcr_replay", by="ToolResultCacheMiddleware")
        return ToolMessage(
            content=copy.deepcopy(entry.get("content", "")),
            tool_call_id=tool_call_id,
            name=tool_name,
            status="success",
            additional_kwargs=kwargs,
        )

    def flush_vcr(self, path: str | Path | None = None) -> Path:
        """Persist recorded in-memory VCR entries to JSON outside the async hot path."""
        target = Path(path or self._config.vcr_cassette_path or "")
        if not str(target):
            raise ValueError("vcr_cassette_path must be set to flush recorded VCR entries")
        with self._vcr_lock:
            payload = {
                "schema_version": 1,
                "entries": copy.deepcopy(self._vcr_entries),
            }
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        return target

    @classmethod
    def from_config(
        cls,
        config: ToolResultCacheConfig,
        *,
        use_shared_store: bool = True,
    ) -> ToolResultCacheMiddleware:
        store = get_shared_tool_result_cache_store(config) if use_shared_store else None
        return cls(config=config, store=store)

    @property
    def store(self) -> ToolResultCacheStore:
        return self._store

    def release_policy_parameters(self) -> dict[str, object]:
        return {
            "enabled": self._config.enabled,
            "backend": self._config.backend,
            "web_ttl_seconds": self._config.web_ttl_seconds,
            "max_entries_per_thread": self._config.max_entries_per_thread,
            "max_tracked_threads": self._config.max_tracked_threads,
            "max_entry_chars": self._config.max_entry_chars,
            "cache_web_tools": self._config.cache_web_tools,
            "cache_file_read_tools": self._config.cache_file_read_tools,
            "vcr_mode": self._config.vcr_mode,
        }

    def get_stats(self, thread_id: str | None = None) -> ToolCacheStats:
        return self._store.get_stats(thread_id)

    def reset(self, thread_id: str | None = None) -> None:
        self._store.reset(thread_id)

    @staticmethod
    def _thread_id(request: ToolCallRequest) -> str:
        runtime = getattr(request, "runtime", None)
        ctx = getattr(runtime, "context", None)
        if isinstance(ctx, dict):
            tid = ctx.get("thread_id")
            if tid:
                return str(tid)
        return "default"

    def _classify_tool(self, tool_name: str) -> str | None:
        if self._config.cache_web_tools and tool_name in _WEB_READ_TOOLS:
            return "web"
        if self._config.cache_file_read_tools and tool_name in _FILE_READ_TOOLS:
            return "file"
        if self._config.cache_file_read_tools and tool_name in _WORKSPACE_SCAN_TOOLS:
            return "scan"
        return None

    @staticmethod
    def _build_hit_message(
        entry: _CacheEntry,
        *,
        tool_name: str,
        tool_call_id: str,
        transform_kind: str = "cached_result",
    ) -> ToolMessage:
        kwargs = copy.deepcopy(entry.additional_kwargs)
        append_tool_transform(kwargs, transform_kind, by="ToolResultCacheMiddleware")
        return ToolMessage(
            content=copy.deepcopy(entry.content),
            tool_call_id=tool_call_id,
            name=tool_name,
            status="success",
            additional_kwargs=kwargs,
        )

    def _begin_invalidation(self, thread_id: str, tool_name: str, raw_args: object) -> str | None:
        if tool_name in _FILE_WRITE_TOOLS:
            args, _ = _normalize_args(tool_name, raw_args)
            path = _normalize_path(args.get("path") or args.get("file_path"))
            self._store.begin_file_write(thread_id, path)
            return path
        if tool_name in _WORKSPACE_MUTATING_TOOLS:
            self._store.begin_workspace_write(thread_id)
        return None

    def _end_invalidation(self, thread_id: str, tool_name: str, path: str | None) -> None:
        if tool_name in _FILE_WRITE_TOOLS:
            self._store.end_file_write(thread_id, path)
        elif tool_name in _WORKSPACE_MUTATING_TOOLS:
            self._store.end_workspace_write(thread_id)

    @override
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        if not self._config.enabled:
            return handler(request)

        tool_name = str(request.tool_call.get("name") or "")
        tool_call_id = str(request.tool_call.get("id") or "cached_call")
        raw_args = request.tool_call.get("args", {})
        thread_id = self._thread_id(request)

        if tool_name in _FILE_WRITE_TOOLS or tool_name in _WORKSPACE_MUTATING_TOOLS:
            write_path = self._begin_invalidation(thread_id, tool_name, raw_args)
            try:
                return handler(request)
            finally:
                self._end_invalidation(thread_id, tool_name, write_path)

        kind = self._classify_tool(tool_name)
        if kind is None:
            self._store.record_bypass(thread_id)
            return handler(request)

        norm_args, target_path = _normalize_args(tool_name, raw_args)
        key = _cache_key(tool_name, norm_args)
        if key is None:
            self._store.record_bypass(thread_id)
            return handler(request)

        if self._config.vcr_mode == "replay":
            cached = self._store.get(thread_id, key, kind=kind, target_path=target_path)
            if cached is not None:
                return self._build_hit_message(cached, tool_name=tool_name, tool_call_id=tool_call_id)
            replayed = self._lookup_vcr_replay(key, tool_name=tool_name, tool_call_id=tool_call_id)
            if replayed is not None:
                return replayed
            file_epoch, ws_epoch = self._store.snapshot_epochs(thread_id, target_path)
            result = handler(request)
            if _is_cacheable_result(result, max_entry_chars=self._config.max_entry_chars):
                assert isinstance(result, ToolMessage)
                ttl = self._config.web_ttl_seconds if kind == "web" else None
                self._store.put(
                    thread_id,
                    key,
                    content=result.content,
                    additional_kwargs=dict(result.additional_kwargs or {}),
                    ttl_seconds=ttl,
                    kind=kind,
                    target_path=target_path,
                    captured_file_epoch=file_epoch,
                    captured_workspace_epoch=ws_epoch,
                )
            return result

        if self._store.is_remote_backend:
            cached = self._store.get(thread_id, key, kind=kind, target_path=target_path)
            if cached is not None:
                return self._build_hit_message(cached, tool_name=tool_name, tool_call_id=tool_call_id)
            file_epoch, ws_epoch = self._store.snapshot_epochs(thread_id, target_path)
            result = handler(request)
            if _is_cacheable_result(result, max_entry_chars=self._config.max_entry_chars):
                assert isinstance(result, ToolMessage)
                ttl = self._config.web_ttl_seconds if kind == "web" else None
                self._store.put(
                    thread_id,
                    key,
                    content=result.content,
                    additional_kwargs=dict(result.additional_kwargs or {}),
                    ttl_seconds=ttl,
                    kind=kind,
                    target_path=target_path,
                    captured_file_epoch=file_epoch,
                    captured_workspace_epoch=ws_epoch,
                )
                self._record_vcr_entry(key, tool_name=tool_name, norm_args=norm_args, result=result)
            return result

        mode, cached, flight = self._store.acquire_sync_flight(thread_id, key, kind=kind, target_path=target_path)
        if mode == "hit" and cached is not None:
            return self._build_hit_message(cached, tool_name=tool_name, tool_call_id=tool_call_id)

        if mode == "wait" and flight is not None:
            flight.event.wait()
            shared = self._store.consume_flight_result(thread_id, flight)
            if shared is not None:
                return self._build_hit_message(
                    shared,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    transform_kind="singleflight_coalesced",
                )
            # Leader failed, returned non-cacheable output, or a concurrent write invalidated the flight.
            file_epoch, ws_epoch = self._store.snapshot_epochs(thread_id, target_path)
            result = handler(request)
            if _is_cacheable_result(result, max_entry_chars=self._config.max_entry_chars):
                assert isinstance(result, ToolMessage)
                ttl = self._config.web_ttl_seconds if kind == "web" else None
                self._store.put(
                    thread_id,
                    key,
                    content=result.content,
                    additional_kwargs=dict(result.additional_kwargs or {}),
                    ttl_seconds=ttl,
                    kind=kind,
                    target_path=target_path,
                    captured_file_epoch=file_epoch,
                    captured_workspace_epoch=ws_epoch,
                )
                self._record_vcr_entry(key, tool_name=tool_name, norm_args=norm_args, result=result)
            return result

        if mode == "leader" and flight is not None:
            stored_entry: _CacheEntry | None = None
            try:
                result = handler(request)
                if _is_cacheable_result(result, max_entry_chars=self._config.max_entry_chars):
                    assert isinstance(result, ToolMessage)
                    ttl = self._config.web_ttl_seconds if kind == "web" else None
                    stored_entry = self._store.put(
                        thread_id,
                        key,
                        content=result.content,
                        additional_kwargs=dict(result.additional_kwargs or {}),
                        ttl_seconds=ttl,
                        kind=kind,
                        target_path=target_path,
                        captured_file_epoch=flight.file_epoch,
                        captured_workspace_epoch=flight.workspace_epoch,
                    )
                    self._record_vcr_entry(key, tool_name=tool_name, norm_args=norm_args, result=result)
                return result
            finally:
                self._store.complete_sync_flight(thread_id, key, flight, entry=stored_entry)

        # Write-barrier active bypass: run directly without populating stale cache or sharing flight.
        file_epoch, ws_epoch = self._store.snapshot_epochs(thread_id, target_path)
        result = handler(request)
        if _is_cacheable_result(result, max_entry_chars=self._config.max_entry_chars):
            assert isinstance(result, ToolMessage)
            ttl = self._config.web_ttl_seconds if kind == "web" else None
            self._store.put(
                thread_id,
                key,
                content=result.content,
                additional_kwargs=dict(result.additional_kwargs or {}),
                ttl_seconds=ttl,
                kind=kind,
                target_path=target_path,
                captured_file_epoch=file_epoch,
                captured_workspace_epoch=ws_epoch,
            )
            self._record_vcr_entry(key, tool_name=tool_name, norm_args=norm_args, result=result)
        return result

    @override
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        if not self._config.enabled:
            return await handler(request)

        tool_name = str(request.tool_call.get("name") or "")
        tool_call_id = str(request.tool_call.get("id") or "cached_call")
        raw_args = request.tool_call.get("args", {})
        thread_id = self._thread_id(request)

        if tool_name in _FILE_WRITE_TOOLS or tool_name in _WORKSPACE_MUTATING_TOOLS:
            if self._store.is_remote_backend:
                write_path = await asyncio.to_thread(self._begin_invalidation, thread_id, tool_name, raw_args)
            else:
                write_path = self._begin_invalidation(thread_id, tool_name, raw_args)
            try:
                return await handler(request)
            finally:
                if self._store.is_remote_backend:
                    await asyncio.to_thread(self._end_invalidation, thread_id, tool_name, write_path)
                else:
                    self._end_invalidation(thread_id, tool_name, write_path)

        kind = self._classify_tool(tool_name)
        if kind is None:
            self._store.record_bypass(thread_id)
            return await handler(request)

        norm_args, target_path = _normalize_args(tool_name, raw_args)
        key = _cache_key(tool_name, norm_args)
        if key is None:
            self._store.record_bypass(thread_id)
            return await handler(request)

        if self._store.is_remote_backend:
            cached = await asyncio.to_thread(self._store.get, thread_id, key, kind=kind, target_path=target_path)
            if cached is not None:
                return self._build_hit_message(cached, tool_name=tool_name, tool_call_id=tool_call_id)
            file_epoch, ws_epoch = await asyncio.to_thread(self._store.snapshot_epochs, thread_id, target_path)
            result = await handler(request)
            if _is_cacheable_result(result, max_entry_chars=self._config.max_entry_chars):
                assert isinstance(result, ToolMessage)
                ttl = self._config.web_ttl_seconds if kind == "web" else None
                await asyncio.to_thread(
                    self._store.put,
                    thread_id,
                    key,
                    content=result.content,
                    additional_kwargs=dict(result.additional_kwargs or {}),
                    ttl_seconds=ttl,
                    kind=kind,
                    target_path=target_path,
                    captured_file_epoch=file_epoch,
                    captured_workspace_epoch=ws_epoch,
                )
                self._record_vcr_entry(key, tool_name=tool_name, norm_args=norm_args, result=result)
            return result

        if self._config.vcr_mode == "replay":
            cached = self._store.get(thread_id, key, kind=kind, target_path=target_path)
            if cached is not None:
                return self._build_hit_message(cached, tool_name=tool_name, tool_call_id=tool_call_id)
            replayed = self._lookup_vcr_replay(key, tool_name=tool_name, tool_call_id=tool_call_id)
            if replayed is not None:
                return replayed
            file_epoch, ws_epoch = self._store.snapshot_epochs(thread_id, target_path)
            result = await handler(request)
            if _is_cacheable_result(result, max_entry_chars=self._config.max_entry_chars):
                assert isinstance(result, ToolMessage)
                ttl = self._config.web_ttl_seconds if kind == "web" else None
                self._store.put(
                    thread_id,
                    key,
                    content=result.content,
                    additional_kwargs=dict(result.additional_kwargs or {}),
                    ttl_seconds=ttl,
                    kind=kind,
                    target_path=target_path,
                    captured_file_epoch=file_epoch,
                    captured_workspace_epoch=ws_epoch,
                )
            return result

        loop = asyncio.get_running_loop()
        mode, cached, flight = self._store.acquire_async_flight(loop, thread_id, key, kind=kind, target_path=target_path)
        if mode == "hit" and cached is not None:
            return self._build_hit_message(cached, tool_name=tool_name, tool_call_id=tool_call_id)

        if mode == "wait" and flight is not None:
            await asyncio.shield(flight.future)
            shared = self._store.consume_flight_result(thread_id, flight)
            if shared is not None:
                return self._build_hit_message(
                    shared,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    transform_kind="singleflight_coalesced",
                )
            file_epoch, ws_epoch = self._store.snapshot_epochs(thread_id, target_path)
            result = await handler(request)
            if _is_cacheable_result(result, max_entry_chars=self._config.max_entry_chars):
                assert isinstance(result, ToolMessage)
                ttl = self._config.web_ttl_seconds if kind == "web" else None
                self._store.put(
                    thread_id,
                    key,
                    content=result.content,
                    additional_kwargs=dict(result.additional_kwargs or {}),
                    ttl_seconds=ttl,
                    kind=kind,
                    target_path=target_path,
                    captured_file_epoch=file_epoch,
                    captured_workspace_epoch=ws_epoch,
                )
                self._record_vcr_entry(key, tool_name=tool_name, norm_args=norm_args, result=result)
            return result

        if mode == "leader" and flight is not None:
            stored_entry: _CacheEntry | None = None
            try:
                result = await handler(request)
                if _is_cacheable_result(result, max_entry_chars=self._config.max_entry_chars):
                    assert isinstance(result, ToolMessage)
                    ttl = self._config.web_ttl_seconds if kind == "web" else None
                    stored_entry = self._store.put(
                        thread_id,
                        key,
                        content=result.content,
                        additional_kwargs=dict(result.additional_kwargs or {}),
                        ttl_seconds=ttl,
                        kind=kind,
                        target_path=target_path,
                        captured_file_epoch=flight.file_epoch,
                        captured_workspace_epoch=flight.workspace_epoch,
                    )
                    self._record_vcr_entry(key, tool_name=tool_name, norm_args=norm_args, result=result)
                return result
            finally:
                self._store.complete_async_flight(loop, thread_id, key, flight, entry=stored_entry)

        file_epoch, ws_epoch = self._store.snapshot_epochs(thread_id, target_path)
        result = await handler(request)
        if _is_cacheable_result(result, max_entry_chars=self._config.max_entry_chars):
            assert isinstance(result, ToolMessage)
            ttl = self._config.web_ttl_seconds if kind == "web" else None
            self._store.put(
                thread_id,
                key,
                content=result.content,
                additional_kwargs=dict(result.additional_kwargs or {}),
                ttl_seconds=ttl,
                kind=kind,
                target_path=target_path,
                captured_file_epoch=file_epoch,
                captured_workspace_epoch=ws_epoch,
            )
            self._record_vcr_entry(key, tool_name=tool_name, norm_args=norm_args, result=result)
        return result
