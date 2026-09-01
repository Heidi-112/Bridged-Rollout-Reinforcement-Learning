from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from aiohttp import web

import BroRL.tunnel_ws.tunnel_client as tunnel_sdk
from BroRL.roll.client import RollClient
from BroRL.roll.client import RolloutHandle
from BroRL.roll.client import _fetch_payload
from BroRL.roll.client import _relay_session_id
from BroRL.roll.client import _unwrap_fetch_envelope
from BroRL.roll.client import build_contract


@pytest.fixture(autouse=True)
def _reset_tunnel_sdk_client():
    # The copied tunnel_ws SDK keeps one global httpx client.  Golden tests run
    # each async test on a fresh loop, so isolate that client to avoid test-only
    # cross-loop reuse.
    tunnel_sdk._http_client = None
    yield
    tunnel_sdk._http_client = None


def _fetch_envelope(body: object, *, status: int = 200) -> dict[str, object]:
    return {
        "status": status,
        "headers": {},
        "body_b64": base64.b64encode(json.dumps(body).encode()).decode(),
        "truncated": False,
        "tunnel_error": None,
    }


@asynccontextmanager
async def _serve(app: web.Application) -> AsyncIterator[str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    sockets = site._server.sockets
    assert sockets
    port = sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


def test_fetch_payload_uses_v24_body_b64_and_client_request_id():
    payload = _fetch_payload(
        method="POST",
        url="http://roll/rollout/start",
        idem="rollout-1",
        body={"rollout_id": "rollout-1"},
        headers={"Idempotency-Key": "rollout-1"},
        timeout_s=12.0,
        max_body_bytes=4096,
    )

    assert payload["client_request_id"] == "rollout-1"
    assert payload["headers"]["Idempotency-Key"] == "rollout-1"
    assert payload["timeout_s"] == 12.0
    assert payload["max_body_bytes"] == 4096
    decoded = json.loads(base64.b64decode(payload["body_b64"]).decode())
    assert decoded == {"rollout_id": "rollout-1"}
    assert "body" not in payload


def test_unwrap_fetch_envelope_decodes_worker_body():
    worker_body = {"status": "accepted", "rollout_id": "r1"}
    envelope = {
        "status": 202,
        "headers": {},
        "body_b64": base64.b64encode(json.dumps(worker_body).encode()).decode(),
        "truncated": False,
        "tunnel_error": None,
    }

    assert _unwrap_fetch_envelope(envelope) == worker_body


def test_unwrap_fetch_envelope_rejects_truncated_body():
    with pytest.raises(RuntimeError, match="truncated"):
        _unwrap_fetch_envelope({"status": 200, "body_b64": "e30=", "truncated": True})


def test_relay_proxy_requires_callback_base_unless_loopback():
    from BroRL.config import BroConfig

    cfg = BroConfig(
        connectivity_mode="relay",
        roll_agent_access_mode="relay_proxy",
        roll_addrs=("http://roll",),
        tunnel_b_fetch_url="http://b",
        callback_relay_base_url="",
        callback_relay_register_url="http://b/v1/session/register",
    )
    with pytest.raises(ValueError, match="BRO_CALLBACK_RELAY_BASE_URL"):
        cfg.validate()

    cfg = BroConfig(
        connectivity_mode="relay",
        roll_agent_access_mode="relay_proxy",
        roll_addrs=("http://roll",),
        tunnel_b_fetch_url="http://b",
        callback_relay_base_url="http://b",
        callback_relay_register_url="",
    )
    with pytest.raises(ValueError, match="BRO_CALLBACK_RELAY_REGISTER_URL"):
        cfg.validate()

    cfg = BroConfig(
        connectivity_mode="relay",
        roll_agent_access_mode="relay_proxy",
        roll_addrs=("http://roll",),
        tunnel_b_fetch_url="http://b",
        callback_relay_base_url="",
        callback_relay_register_url="",
        relay_loopback_ok=True,
    )
    cfg.validate()


def test_default_profile_is_direct_proxy(monkeypatch):
    from BroRL.config import BroConfig

    monkeypatch.delenv("BRO_CONNECTIVITY_MODE", raising=False)
    monkeypatch.delenv("BRO_ROLL_AGENT_ACCESS_MODE", raising=False)
    monkeypatch.delenv("BRO_TUNNEL_B_FETCH_URL", raising=False)
    monkeypatch.delenv("BRO_CALLBACK_RELAY_BASE_URL", raising=False)
    monkeypatch.delenv("BRO_CALLBACK_RELAY_REGISTER_URL", raising=False)
    monkeypatch.setenv("BRO_ROLL_ADDRS", "http://roll.example.invalid")

    cfg = BroConfig.from_env(None)

    assert cfg.connectivity_mode == "direct"
    assert cfg.roll_agent_access_mode == "direct_proxy"
    assert cfg.roll_addrs == ("http://roll.example.invalid",)


def test_control_and_callback_modes_are_independent():
    from BroRL.config import BroConfig

    relay_control_direct_callback = BroConfig(
        connectivity_mode="relay",
        roll_agent_access_mode="direct_proxy",
        roll_addrs=("http://roll",),
        tunnel_b_fetch_url="http://tunnel",
    )
    relay_control_direct_callback.validate()

    direct_control_relay_callback = BroConfig(
        connectivity_mode="direct",
        roll_agent_access_mode="relay_proxy",
        roll_addrs=("http://roll",),
        callback_relay_base_url="http://callback",
        callback_relay_register_url="http://callback/v1/session/register",
    )
    direct_control_relay_callback.validate()


def test_proxy_advertise_host_ignores_slime_head_host(monkeypatch):
    from BroRL.config import BroConfig

    monkeypatch.setenv("SLIME_HEAD_HOST", "head-node-should-not-be-used")
    monkeypatch.setenv("BRO_PROXY_ADVERTISE_HOST", "worker-node-ip")
    cfg = BroConfig(connectivity_mode="direct", proxy_port=0)

    assert cfg.proxy_advertise_host == "worker-node-ip"
    assert cfg.direct_proxy_root(23456) == "http://worker-node-ip:23456"


def test_proxy_advertise_host_uses_current_process_ip_without_manual_host(monkeypatch):
    from BroRL.config import BroConfig

    monkeypatch.delenv("BRO_PROXY_ADVERTISE_HOST", raising=False)
    monkeypatch.setenv("SLIME_HEAD_HOST", "head-node-should-not-be-used")
    cfg = BroConfig(connectivity_mode="direct", proxy_port=0)

    assert cfg.proxy_advertise_host != "head-node-should-not-be-used"
    assert cfg.direct_proxy_root(23456) == f"http://{cfg.proxy_advertise_host}:23456"


@pytest.mark.asyncio
async def test_callback_relay_registers_full_key_and_contract_session_id():
    from BroRL.config import BroConfig

    captured: dict[str, object] = {}
    app = web.Application()

    async def register(req: web.Request) -> web.Response:
        captured["body"] = await req.json()
        captured["register_idem"] = req.headers.get("Idempotency-Key")
        return web.json_response({"registered": True})

    async def close(req: web.Request) -> web.Response:
        captured["close"] = await req.json()
        captured["close_idem"] = req.headers.get("Idempotency-Key")
        return web.json_response({"closed": True})

    app.router.add_post("/v1/session/register", register)
    app.router.add_post("/v1/session/close", close)

    async with _serve(app) as relay_url:
        cfg = BroConfig(
            connectivity_mode="direct",
            roll_agent_access_mode="relay_proxy",
            roll_addrs=("http://roll",),
            callback_relay_base_url=relay_url,
            callback_relay_register_url=f"{relay_url}/v1/session/register",
            callback_relay_ttl_s=123.0,
            callback_relay_complete_ttl_s=77.0,
        )
        client = RollClient(cfg, proxy_root_url="http://bro-proxy:9000")
        urls = await client.prepare_callback_route("full-session-key", "rollout-1", "full-session-key", ttl_s=456.0)
        expected = _relay_session_id("rollout-1")

        assert captured["body"] == {
            "relay_session_id": expected,
            "bro_base_url": "http://bro-proxy:9000",
            "session_api_key": "full-session-key",
            "ttl_seconds": 456.0,
        }
        assert captured["register_idem"] == "rollout-1:callback-register"
        assert urls.relay_session_id == expected
        assert urls.callback_relay_base_url == relay_url
        assert "/session/forward/" not in urls.proxy_root_url

        contract = build_contract(
            sid="full-session-key",
            rollout_id="rollout-1",
            task_id="task-1",
            timeout_s=30,
            urls=urls,
            rollout_params={},
            timeout_policy={"schema_version": 1, "total_timeout_s": 99.0},
        )
        assert contract["relay_session_id"] == expected
        assert contract["callback_relay_base_url"] == relay_url
        assert contract["roll_proxy_required"] is True
        assert contract["timeout_policy"] == {"schema_version": 1, "total_timeout_s": 99.0}

        await client.deregister_callback("rollout-1")
        assert captured["close"] == {"relay_session_id": expected, "complete_ack_ttl_seconds": 77.0}
        assert captured["close_idem"] == "rollout-1:callback-close"


@pytest.mark.asyncio
async def test_roll_client_relay_control_requests_use_stable_idempotency_keys():
    from BroRL.config import BroConfig

    calls: list[dict[str, object]] = []
    app = web.Application()

    async def fetch(req: web.Request) -> web.Response:
        payload = await req.json()
        calls.append(
            {
                "outer_idem": req.headers.get("Idempotency-Key"),
                "client_request_id": payload.get("client_request_id"),
                "worker_idem": (payload.get("headers") or {}).get("Idempotency-Key"),
                "method": payload.get("method"),
                "url": payload.get("url"),
                "max_body_bytes": payload.get("max_body_bytes"),
                "body": json.loads(base64.b64decode(payload["body_b64"]).decode()) if payload.get("body_b64") else None,
            }
        )
        return web.json_response(_fetch_envelope({"ok": True}))

    app.router.add_post("/fetch", fetch)

    async with _serve(app) as tunnel_url:
        cfg = BroConfig(
            connectivity_mode="relay",
            roll_agent_access_mode="relay_proxy",
            roll_addrs=("http://roll",),
            tunnel_b_fetch_url=tunnel_url,
            callback_relay_base_url="http://callback-b",
            callback_relay_register_url="http://callback-b/v1/session/register",
            tunnel_fetch_max_body_bytes=123456,
        )
        client = RollClient(cfg, proxy_root_url="http://bro-proxy:9000")
        handle = RolloutHandle(
            rollout_id="rollout-ctrl-1",
            addr="http://roll-server",
            status_url="http://roll-server/rollout/rollout-ctrl-1/status",
            cancel_url="http://roll-server/rollout/rollout-ctrl-1/cancel",
        )

        await client.start_rollout(handle, {"rollout_id": "rollout-ctrl-1"})
        await client.status(handle)
        await client.cancel(handle)

    assert [call["outer_idem"] for call in calls] == [
        "rollout-ctrl-1:start",
        "rollout-ctrl-1:status",
        "rollout-ctrl-1:cancel",
    ]
    assert [call["client_request_id"] for call in calls] == [
        "rollout-ctrl-1:start",
        "rollout-ctrl-1:status",
        "rollout-ctrl-1:cancel",
    ]
    assert calls[0]["worker_idem"] == "rollout-ctrl-1:start"
    assert calls[1]["worker_idem"] == "rollout-ctrl-1:status"
    assert calls[2]["worker_idem"] == "rollout-ctrl-1:cancel"
    assert [call["max_body_bytes"] for call in calls] == [123456, 123456, 123456]


@pytest.mark.asyncio
async def test_roll_client_retries_transient_tunnel_error_with_same_key():
    from BroRL.config import BroConfig

    calls: list[dict[str, object]] = []
    app = web.Application()

    async def fetch(req: web.Request) -> web.Response:
        payload = await req.json()
        calls.append({"outer_idem": req.headers.get("Idempotency-Key"), "client_request_id": payload.get("client_request_id")})
        if len(calls) == 1:
            return web.json_response(
                {"tunnel_error": True, "error_detail": "no websocket", "status": 503},
                headers={"X-Tunnel-Status": "tunnel_error", "X-Tunnel-Error-Code": "tunnel:no_ws"},
            )
        return web.json_response(_fetch_envelope({"status": "accepted"}))

    app.router.add_post("/fetch", fetch)

    async with _serve(app) as tunnel_url:
        cfg = BroConfig(
            connectivity_mode="relay",
            roll_agent_access_mode="relay_proxy",
            roll_addrs=("http://roll",),
            tunnel_b_fetch_url=tunnel_url,
            callback_relay_base_url="http://callback-b",
            callback_relay_register_url="http://callback-b/v1/session/register",
            tunnel_fetch_max_retries=2,
            tunnel_fetch_retry_base_s=0,
            tunnel_fetch_retry_max_s=0,
        )
        client = RollClient(cfg, proxy_root_url="http://bro-proxy:9000")
        handle = RolloutHandle(
            rollout_id="rollout-retry-1",
            addr="http://roll-server",
            status_url="http://roll-server/rollout/rollout-retry-1/status",
            cancel_url="http://roll-server/rollout/rollout-retry-1/cancel",
        )

        assert await client.start_rollout(handle, {"rollout_id": "rollout-retry-1"}) == {"status": "accepted"}

    assert calls == [
        {"outer_idem": "rollout-retry-1:start", "client_request_id": "rollout-retry-1:start"},
        {"outer_idem": "rollout-retry-1:start", "client_request_id": "rollout-retry-1:start"},
    ]


@pytest.mark.asyncio
async def test_roll_client_does_not_retry_worker_4xx():
    from BroRL.config import BroConfig

    calls = 0
    app = web.Application()

    async def fetch(req: web.Request) -> web.Response:
        nonlocal calls
        calls += 1
        return web.json_response(_fetch_envelope({"error": "bad contract"}, status=400))

    app.router.add_post("/fetch", fetch)

    async with _serve(app) as tunnel_url:
        cfg = BroConfig(
            connectivity_mode="relay",
            roll_agent_access_mode="relay_proxy",
            roll_addrs=("http://roll",),
            tunnel_b_fetch_url=tunnel_url,
            callback_relay_base_url="http://callback-b",
            callback_relay_register_url="http://callback-b/v1/session/register",
            tunnel_fetch_max_retries=3,
            tunnel_fetch_retry_base_s=0,
            tunnel_fetch_retry_max_s=0,
        )
        client = RollClient(cfg, proxy_root_url="http://bro-proxy:9000")
        handle = RolloutHandle(
            rollout_id="rollout-4xx-1",
            addr="http://roll-server",
            status_url="http://roll-server/rollout/rollout-4xx-1/status",
            cancel_url="http://roll-server/rollout/rollout-4xx-1/cancel",
        )
        with pytest.raises(RuntimeError, match="ROLL worker failed 400"):
            await client.start_rollout(handle, {"rollout_id": "rollout-4xx-1"})

    assert calls == 1


@pytest.mark.asyncio
async def test_roll_client_direct_control_retries_with_stable_keys_and_auth():
    from BroRL.config import BroConfig

    calls: list[tuple[str, str | None, str | None]] = []
    start_attempts = 0
    app = web.Application()

    async def start(req: web.Request) -> web.Response:
        nonlocal start_attempts
        start_attempts += 1
        calls.append(("start", req.headers.get("Idempotency-Key"), req.headers.get("Authorization")))
        if start_attempts == 1:
            return web.json_response({"error": "temporary"}, status=503)
        return web.json_response({"status": "accepted"})

    async def status(req: web.Request) -> web.Response:
        calls.append(("status", req.headers.get("Idempotency-Key"), req.headers.get("Authorization")))
        return web.json_response({"status": "running"})

    async def cancel(req: web.Request) -> web.Response:
        calls.append(("cancel", req.headers.get("Idempotency-Key"), req.headers.get("Authorization")))
        return web.json_response({"status": "cancelled"})

    app.router.add_post("/rollout/start", start)
    app.router.add_get("/rollout/direct-1/status", status)
    app.router.add_post("/rollout/direct-1/cancel", cancel)

    async with _serve(app) as roll_url:
        cfg = BroConfig(
            connectivity_mode="direct",
            roll_agent_access_mode="direct_proxy",
            roll_addrs=(roll_url,),
            roll_control_auth="control-secret",
            tunnel_fetch_max_retries=2,
            tunnel_fetch_retry_base_s=0,
            tunnel_fetch_retry_max_s=0,
        )
        client = RollClient(cfg, proxy_root_url="http://bro-proxy:9000")
        handle = RolloutHandle(
            rollout_id="direct-1",
            addr=roll_url,
            status_url=f"{roll_url}/rollout/direct-1/status",
            cancel_url=f"{roll_url}/rollout/direct-1/cancel",
        )

        assert await client.start_rollout(handle, {"rollout_id": "direct-1"}) == {"status": "accepted"}
        assert await client.status(handle) == {"status": "running"}
        assert await client.cancel(handle) is None

    assert calls == [
        ("start", "direct-1:start", "Bearer control-secret"),
        ("start", "direct-1:start", "Bearer control-secret"),
        ("status", "direct-1:status", "Bearer control-secret"),
        ("cancel", "direct-1:cancel", "Bearer control-secret"),
    ]
