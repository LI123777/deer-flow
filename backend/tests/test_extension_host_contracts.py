"""Host/extension compatibility checks that core CI must own.

The bundled examples' own suites live behind the `bundled_extension` marker, so
an example regression cannot red an unrelated core PR. These checks are the
other side of that split: they assert what the host promises any extension
(API-version gates and the authorization gate on contributed routes), and they
belong to the core shards even when an example package is the payload.
"""

from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from deerflow.extensions.loader import ExtensionSpec, load_extensions


@pytest.mark.parametrize("host_version", ["0.2.10", "0.2.11"])
def test_extension_requiring_a_newer_host_api_is_rejected(tmp_path, monkeypatch, host_version):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/deerflow-extension-agent-teams"))
    monkeypatch.setattr("deerflow.extensions.loader.API_VERSION", host_version)
    loaded, diagnostics = load_extensions([ExtensionSpec(use="deerflow_extension_agent_teams:install", config={"enabled": True, "storage_path": str(tmp_path / "teams.sqlite")})])

    if host_version == "0.2.10":
        assert not loaded.plugins
        assert len(diagnostics) == 1
        assert "requires extension-api 0.2.11, host provides 0.2.10" in diagnostics[0].message
    else:
        assert not diagnostics
        assert len(loaded.plugins) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize("root_path", ["", "/proxy"])
async def test_stale_browser_viewer_never_reaches_contributed_routes(monkeypatch, method, root_path):
    from app.gateway.auth_middleware import AuthMiddleware

    async def user(request):
        return SimpleNamespace(id="bob", system_role="admin")

    async def permissions(*args, **kwargs):
        return []

    monkeypatch.setattr("app.gateway.auth_middleware.is_auth_disabled", lambda: False)
    monkeypatch.setattr("app.gateway.deps.get_current_user_from_request", user)
    monkeypatch.setattr("app.gateway.auth_middleware.resolve_route_permissions", permissions)
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    calls = []

    @app.api_route("/api/extensions/example/documents", methods=["GET", "POST"])
    async def contributed():
        calls.append("provider")
        return {"ok": True}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, root_path=root_path), base_url="http://test", cookies={"access_token": "session-b"}) as client:
        path = root_path + "/api/extensions/example/documents"
        stale = await client.request(method, path, headers={"X-Deerflow-Plugin-Viewer": "alice"})
        assert stale.status_code == 409
        assert calls == []
        for header in ({"X-Deerflow-Plugin-Viewer": "bob"}, {}):
            assert (await client.request(method, path, headers=header)).status_code == 200
        assert calls == ["provider", "provider"]


# --- Tool-result transform trail: one format, two writers -------------------
#
# An extension that rewrites a ToolMessage cannot import the host helper under
# `deerflow.agents.middlewares`, so the contract side lives in
# `deerflow_extension_api.tool_transform`. These cases hold both writers to the
# same key and entry shape, because a divergence silently breaks UI and receipt
# classification instead of raising.

_DIGEST = "b" * 64


def test_transform_key_is_shared_between_contract_and_host() -> None:
    from deerflow_extension_api import TOOL_TRANSFORMS_KEY as api_key

    from deerflow.agents.middlewares.tool_transform_meta import TOOL_TRANSFORMS_KEY as host_key

    assert api_key == host_key


def test_extension_transform_entry_is_readable_by_the_host() -> None:
    from deerflow_extension_api import append_tool_transform

    from deerflow.agents.middlewares.tool_transform_meta import (
        read_tool_transforms,
        tool_result_source_digest,
    )

    kwargs: dict = {}
    append_tool_transform(kwargs, "cache_aware_epoch_compacted", by="CacheAwareContextMiddleware", source_sha256=_DIGEST)

    message = SimpleNamespace(additional_kwargs=kwargs)
    assert read_tool_transforms(message) == (
        {
            "kind": "cache_aware_epoch_compacted",
            "by": "CacheAwareContextMiddleware",
            "version": "1",
            "source_sha256": _DIGEST,
        },
    )
    assert tool_result_source_digest(message) == _DIGEST


def test_host_transform_entry_is_readable_by_the_contract() -> None:
    from deerflow_extension_api import read_tool_transforms, tool_result_source_digest

    from deerflow.agents.middlewares.tool_transform_meta import append_tool_transform as host_append

    kwargs: dict = {}
    host_append(kwargs, "externalized", by="ToolOutputBudgetMiddleware", source_sha256=_DIGEST)

    message = SimpleNamespace(additional_kwargs=kwargs)
    assert [entry["kind"] for entry in read_tool_transforms(message)] == ["externalized"]
    assert tool_result_source_digest(message) == _DIGEST


def test_transform_trail_keeps_append_order_and_ignores_malformed_digests() -> None:
    from deerflow_extension_api import append_tool_transform, tool_result_source_digest

    from deerflow.agents.middlewares.tool_transform_meta import append_tool_transform as host_append
    from deerflow.agents.middlewares.tool_transform_meta import read_tool_transforms

    kwargs: dict = {}
    append_tool_transform(kwargs, "first", by="extension", source_sha256="not-a-digest")
    host_append(kwargs, "second", by="host")

    message = SimpleNamespace(additional_kwargs=kwargs)
    assert [entry["kind"] for entry in read_tool_transforms(message)] == ["first", "second"]
    assert tool_result_source_digest(message) is None
