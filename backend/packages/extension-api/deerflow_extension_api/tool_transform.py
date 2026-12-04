"""Transform-trail metadata for a tool result an extension rewrote.

A middleware that shortens a ``ToolMessage`` between the tool call and the
model shows the model different bytes than the tool returned. Observers — the
UI, the audit trail, receipt verification — must classify that change from a
declared entry, never by guessing from the output wording.

The host keeps the trail under ``deerflow_tool_transforms`` in
``additional_kwargs``, one entry per applied transform, ordered by application:
the last entry produced the final visible bytes. The host's own middlewares
write that key through
``deerflow.agents.middlewares.tool_transform_meta``. This module is the contract
side of the same format, so an extension that must not import host internals can
still record a transform the host will read back unchanged.

Keep the two implementations in step: ``tests/test_extension_transform_contract.py``
asserts that an entry written here is readable by the host helper.
"""

from __future__ import annotations

import re

TOOL_TRANSFORMS_KEY = "deerflow_tool_transforms"
_SHA256_HEX = re.compile(r"[0-9a-f]{64}\Z")


def append_tool_transform(
    additional_kwargs: dict,
    kind: str,
    *,
    by: str,
    version: str = "1",
    source_sha256: str | None = None,
) -> None:
    """Append one transform entry to ``additional_kwargs`` in place.

    ``kind`` names what happened (``"externalized"``, ``"shortened"``, a policy
    specific name), and ``by`` names the middleware that did it.

    ``source_sha256`` names the content the transform replaced. A replacement
    can embed per-call data (a file handle, a character count), so its own bytes
    are not a stable identity for the output the tool returned; observers that
    compare results across calls need the source digest instead.
    """
    trail = additional_kwargs.get(TOOL_TRANSFORMS_KEY)
    if not isinstance(trail, list):
        trail = []
    entry: dict[str, str] = {"kind": kind, "by": by, "version": version}
    if source_sha256 is not None:
        entry["source_sha256"] = source_sha256
    additional_kwargs[TOOL_TRANSFORMS_KEY] = [*trail, entry]


def read_tool_transforms(message: object) -> tuple[dict[str, str], ...]:
    """Return the transform entries recorded on a message, oldest first."""
    kwargs = getattr(message, "additional_kwargs", None)
    trail = kwargs.get(TOOL_TRANSFORMS_KEY) if isinstance(kwargs, dict) else None
    if not isinstance(trail, list):
        return ()
    return tuple(entry for entry in trail if isinstance(entry, dict) and isinstance(entry.get("kind"), str))


def tool_result_source_digest(message: object) -> str | None:
    """Digest of the content the first recorded replacement started from."""
    for entry in read_tool_transforms(message):
        digest = entry.get("source_sha256")
        if isinstance(digest, str) and _SHA256_HEX.match(digest):
            return digest
    return None
