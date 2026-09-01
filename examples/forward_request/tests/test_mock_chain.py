from __future__ import annotations

import asyncio
import importlib.util
import os
from pathlib import Path
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import aiohttp
import pytest
from aiohttp import web

from . import mock_brorl_server

ROOT = Path(__file__).resolve().parents[1]


def _load_server(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


a_server = _load_server("forward_request_a_machine_server", "a_machine/server.py")
b_server = _load_server("forward_request_b_machine_server", "b_machine/server.py")
roll_server = _load_server("forward_request_roll_machine_server", "roll_machine/server.py")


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


@pytest.mark.asyncio
async def test_roll_to_brorl_chain_replays_duplicate_request(tmp_path, monkeypatch):
    monkeypatch.setenv("BRORL_B_DB_PATH", str(tmp_path / "b.sqlite3"))
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_DB", str(tmp_path / "outbox.sqlite3"))
    monkeypatch.setenv("MOCK_BRO_RESPONSE_CHARS", "128")

    mock_app = mock_brorl_server.create_app()
    async with _serve(mock_app) as mock_url:
        b_app = b_server.create_app()
        async with _serve(b_app) as b_url:
            monkeypatch.setenv("BRORL_B_INGRESS_BASE_URL", b_url)
            a_app = a_server.create_app()
            async with _serve(a_app) as a_url:
                monkeypatch.setenv("ROLL_CALLBACK_RELAY_BASE_URL", f"{a_url}/brorl")
                monkeypatch.setenv("ROLL_RELAY_SESSION_ID", "rs-test")
                monkeypatch.setenv("ROLL_PROXY_POLL_INTERVAL_S", "0.01")
                roll_app = roll_server.create_app()
                async with _serve(roll_app) as roll_url:
                    async with aiohttp.ClientSession() as client:
                        reg = await client.post(
                            f"{a_url}/brorl/v1/session/register",
                            json={
                                "relay_session_id": "rs-test",
                                "bro_base_url": mock_url,
                                "session_api_key": "sid-test",
                                "rollout_id": "rollout-test",
                            },
                        )
                        assert reg.status == 200

                        headers = {
                            "Authorization": "Bearer sid-test",
                            "Idempotency-Key": "rollout-test:llm:1",
                            "X-Bro-Rollout-Id": "rollout-test",
                        }
                        body = {"model": "qwen", "messages": [{"role": "user", "content": "hello"}], "stream": False}
                        r1, r2 = await asyncio.gather(
                            client.post(f"{roll_url}/v1/chat/completions", json=body, headers=headers),
                            client.post(f"{roll_url}/v1/chat/completions", json=body, headers=headers),
                        )
                        assert r1.status == 200
                        assert r2.status == 200
                        assert mock_app["calls"] == 1


@pytest.mark.asyncio
async def test_complete_outbox_reaches_brorl(tmp_path, monkeypatch):
    monkeypatch.setenv("BRORL_B_DB_PATH", str(tmp_path / "b.sqlite3"))
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_DB", str(tmp_path / "outbox.sqlite3"))

    mock_app = mock_brorl_server.create_app()
    async with _serve(mock_app) as mock_url:
        b_app = b_server.create_app()
        async with _serve(b_app) as b_url:
            monkeypatch.setenv("BRORL_B_INGRESS_BASE_URL", b_url)
            a_app = a_server.create_app()
            async with _serve(a_app) as a_url:
                monkeypatch.setenv("ROLL_CALLBACK_RELAY_BASE_URL", f"{a_url}/brorl")
                monkeypatch.setenv("ROLL_RELAY_SESSION_ID", "rs-complete")
                monkeypatch.setenv("ROLL_PROXY_POLL_INTERVAL_S", "0.01")
                monkeypatch.setenv("ROLL_PROXY_OUTBOX_INTERVAL_S", "0.01")
                roll_app = roll_server.create_app()
                async with _serve(roll_app) as roll_url:
                    async with aiohttp.ClientSession() as client:
                        await client.post(
                            f"{a_url}/brorl/v1/session/register",
                            json={
                                "relay_session_id": "rs-complete",
                                "bro_base_url": mock_url,
                                "session_api_key": "sid-complete",
                                "rollout_id": "rollout-complete",
                            },
                        )
                        resp = await client.post(
                            f"{roll_url}/rl/complete",
                            json={"rollout_id": "rollout-complete", "status": "completed", "reward": 1.0},
                            headers={"Authorization": "Bearer sid-complete"},
                        )
                        assert resp.status == 200
                        for _ in range(100):
                            if mock_app["complete_calls"] >= 1:
                                break
                            await asyncio.sleep(0.02)
                        assert mock_app["complete_calls"] == 1
                        assert mock_app["complete_keys"] == ["rollout-complete:complete"]


@pytest.mark.asyncio
async def test_roll_proxy_requires_session_mapping_without_default(tmp_path, monkeypatch):
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_DB", str(tmp_path / "outbox.sqlite3"))
    monkeypatch.setenv("ROLL_CALLBACK_RELAY_BASE_URL", "http://127.0.0.1:9/brorl")
    monkeypatch.delenv("ROLL_RELAY_SESSION_ID", raising=False)
    roll_app = roll_server.create_app()
    async with _serve(roll_app) as roll_url:
        async with aiohttp.ClientSession() as client:
            resp = await client.post(
                f"{roll_url}/v1/chat/completions",
                json={"model": "qwen", "messages": [{"role": "user", "content": "hello"}], "stream": False},
                headers={"Authorization": "Bearer sid-missing"},
            )
            assert resp.status == 400


@pytest.mark.asyncio
async def test_session_configure_routes_without_default(tmp_path, monkeypatch):
    monkeypatch.setenv("BRORL_B_DB_PATH", str(tmp_path / "b.sqlite3"))
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_DB", str(tmp_path / "outbox.sqlite3"))
    monkeypatch.delenv("ROLL_RELAY_SESSION_ID", raising=False)
    monkeypatch.setenv("ROLL_PROXY_POLL_INTERVAL_S", "0.01")

    mock_app = mock_brorl_server.create_app()
    async with _serve(mock_app) as mock_url:
        b_app = b_server.create_app()
        async with _serve(b_app) as b_url:
            monkeypatch.setenv("BRORL_B_INGRESS_BASE_URL", b_url)
            a_app = a_server.create_app()
            async with _serve(a_app) as a_url:
                monkeypatch.setenv("ROLL_CALLBACK_RELAY_BASE_URL", f"{a_url}/brorl")
                roll_app = roll_server.create_app()
                async with _serve(roll_app) as roll_url:
                    async with aiohttp.ClientSession() as client:
                        await client.post(
                            f"{a_url}/brorl/v1/session/register",
                            json={
                                "relay_session_id": "rs-config",
                                "bro_base_url": mock_url,
                                "session_api_key": "sid-config",
                                "rollout_id": "rollout-config",
                            },
                        )
                        cfg = await client.post(
                            f"{roll_url}/session/configure",
                            json={"session_api_key": "sid-config", "relay_session_id": "rs-config"},
                        )
                        assert cfg.status == 200
                        resp = await client.post(
                            f"{roll_url}/v1/chat/completions",
                            json={"model": "qwen", "messages": [{"role": "user", "content": "hello"}], "stream": False},
                            headers={"Authorization": "Bearer sid-config", "X-Bro-Rollout-Id": "rollout-config"},
                        )
                        assert resp.status == 200
                        assert mock_app["calls"] == 1


@pytest.mark.asyncio
async def test_models_probe_is_local(tmp_path, monkeypatch):
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_DB", str(tmp_path / "outbox.sqlite3"))
    roll_app = roll_server.create_app()
    async with _serve(roll_app) as roll_url:
        async with aiohttp.ClientSession() as client:
            resp = await client.get(f"{roll_url}/v1/models")
            assert resp.status == 200
            body = await resp.json()
            assert body["object"] == "list"


@pytest.mark.asyncio
async def test_complete_outbox_stops_on_410(tmp_path, monkeypatch):
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_DB", str(tmp_path / "outbox.sqlite3"))
    monkeypatch.setenv("ROLL_PROXY_POLL_INTERVAL_S", "0.01")
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_INTERVAL_S", "0.01")
    fake = web.Application()

    async def gone(_request: web.Request) -> web.Response:
        return web.json_response({"error": "gone"}, status=410)

    fake.router.add_post("/brorl/v1/session/submit/{relay_session_id}/{path:.*}", gone)
    async with _serve(fake) as fake_url:
        monkeypatch.setenv("ROLL_CALLBACK_RELAY_BASE_URL", f"{fake_url}/brorl")
        roll_app = roll_server.create_app()
        async with _serve(roll_app) as roll_url:
            async with aiohttp.ClientSession() as client:
                resp = await client.post(
                    f"{roll_url}/rl/complete",
                    json={"relay_session_id": "missing", "rollout_id": "rollout-late", "status": "completed", "reward": 1.0},
                )
                assert resp.status == 200
                for _ in range(100):
                    rows = roll_app["outbox"].db.execute("SELECT done,last_error FROM complete_outbox").fetchall()
                    if rows and rows[0]["done"] == 1:
                        break
                    await asyncio.sleep(0.02)
                rows = roll_app["outbox"].db.execute("SELECT done,last_error FROM complete_outbox").fetchall()
                assert rows[0]["done"] == 1


@pytest.mark.asyncio
async def test_complete_outbox_stops_on_404(tmp_path, monkeypatch):
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_DB", str(tmp_path / "outbox.sqlite3"))
    monkeypatch.setenv("ROLL_PROXY_POLL_INTERVAL_S", "0.01")
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_INTERVAL_S", "0.01")
    fake = web.Application()

    async def missing(_request: web.Request) -> web.Response:
        return web.json_response({"error": "not found"}, status=404)

    fake.router.add_post("/brorl/v1/session/submit/{relay_session_id}/{path:.*}", missing)
    async with _serve(fake) as fake_url:
        monkeypatch.setenv("ROLL_CALLBACK_RELAY_BASE_URL", f"{fake_url}/brorl")
        roll_app = roll_server.create_app()
        async with _serve(roll_app) as roll_url:
            async with aiohttp.ClientSession() as client:
                resp = await client.post(
                    f"{roll_url}/rl/complete",
                    json={"relay_session_id": "missing", "rollout_id": "rollout-missing", "status": "completed", "reward": 1.0},
                )
                assert resp.status == 200
                for _ in range(100):
                    rows = roll_app["outbox"].db.execute("SELECT done,last_error FROM complete_outbox").fetchall()
                    if rows and rows[0]["done"] == 1:
                        break
                    await asyncio.sleep(0.02)
                rows = roll_app["outbox"].db.execute("SELECT done,last_error FROM complete_outbox").fetchall()
                assert rows[0]["done"] == 1
                assert "404" in rows[0]["last_error"]


@pytest.mark.asyncio
async def test_submit_terminal_4xx_is_not_retried(tmp_path, monkeypatch):
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_DB", str(tmp_path / "outbox.sqlite3"))
    monkeypatch.setenv("ROLL_PROXY_SUBMIT_ATTEMPTS", "3")
    fake = web.Application()
    fake["submit_calls"] = 0

    async def missing(_request: web.Request) -> web.Response:
        fake["submit_calls"] += 1
        return web.json_response({"error": "not found"}, status=404)

    fake.router.add_post("/brorl/v1/session/submit/{relay_session_id}/{path:.*}", missing)
    async with _serve(fake) as fake_url:
        monkeypatch.setenv("ROLL_CALLBACK_RELAY_BASE_URL", f"{fake_url}/brorl")
        roll_app = roll_server.create_app()
        async with _serve(roll_app) as roll_url:
            async with aiohttp.ClientSession() as client:
                resp = await client.post(
                    f"{roll_url}/v1/chat/completions",
                    json={"relay_session_id": "missing", "model": "qwen", "messages": [{"role": "user", "content": "hello"}], "stream": False},
                    headers={"Authorization": "Bearer sid-missing", "Idempotency-Key": "rollout-missing:llm:1"},
                )
                await resp.read()
                assert resp.status == 500
                assert fake["submit_calls"] == 1


@pytest.mark.asyncio
async def test_submit_retryable_gateway_4xx_is_retried(tmp_path, monkeypatch):
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_DB", str(tmp_path / "outbox.sqlite3"))
    monkeypatch.setenv("ROLL_PROXY_SUBMIT_ATTEMPTS", "3")
    monkeypatch.setenv("ROLL_PROXY_POLL_INTERVAL_S", "0.01")
    fake = web.Application()
    fake["submit_calls"] = 0

    async def submit(_request: web.Request) -> web.Response:
        fake["submit_calls"] += 1
        if fake["submit_calls"] == 1:
            return web.Response(status=429, text="<html>too many requests</html>", content_type="text/html")
        return web.json_response({"task_id": "task-retry-429", "reused": False})

    async def query(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "terminal": True,
                "status": "completed",
                "response": {"status": 200, "headers": {"Content-Type": "application/json"}, "body_b64": roll_server.b64({"ok": True})},
            }
        )

    async def ack(_request: web.Request) -> web.Response:
        return web.json_response({"acked": True})

    fake.router.add_post("/brorl/v1/session/submit/{relay_session_id}/{path:.*}", submit)
    fake.router.add_get("/brorl/v1/session/query/{relay_session_id}/{task_id}", query)
    fake.router.add_post("/brorl/v1/session/ack/{relay_session_id}/{task_id}", ack)
    async with _serve(fake) as fake_url:
        monkeypatch.setenv("ROLL_CALLBACK_RELAY_BASE_URL", f"{fake_url}/brorl")
        roll_app = roll_server.create_app()
        async with _serve(roll_app) as roll_url:
            async with aiohttp.ClientSession() as client:
                resp = await client.post(
                    f"{roll_url}/v1/chat/completions",
                    json={"relay_session_id": "rs-gateway-429", "model": "qwen", "messages": [{"role": "user", "content": "hello"}], "stream": False},
                    headers={"Authorization": "Bearer sid-gateway", "Idempotency-Key": "rollout-gateway:llm:1"},
                )
                body = await resp.json()
                assert resp.status == 200
                assert body["ok"] is True
                assert fake["submit_calls"] == 2


@pytest.mark.asyncio
async def test_query_parse_error_limit_stops_bad_gateway_window(tmp_path, monkeypatch):
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_DB", str(tmp_path / "outbox.sqlite3"))
    monkeypatch.setenv("ROLL_PROXY_POLL_INTERVAL_S", "0.01")
    monkeypatch.setenv("ROLL_PROXY_QUERY_PARSE_ERROR_LIMIT", "2")
    fake = web.Application()
    fake["query_calls"] = 0

    async def submit(_request: web.Request) -> web.Response:
        return web.json_response({"task_id": "task-query-bad-window", "reused": False})

    async def query(_request: web.Request) -> web.Response:
        fake["query_calls"] += 1
        return web.Response(status=502, text="<html>bad gateway</html>", content_type="text/html")

    fake.router.add_post("/brorl/v1/session/submit/{relay_session_id}/{path:.*}", submit)
    fake.router.add_get("/brorl/v1/session/query/{relay_session_id}/{task_id}", query)
    async with _serve(fake) as fake_url:
        monkeypatch.setenv("ROLL_CALLBACK_RELAY_BASE_URL", f"{fake_url}/brorl")
        roll_app = roll_server.create_app()
        async with _serve(roll_app) as roll_url:
            async with aiohttp.ClientSession() as client:
                resp = await client.post(
                    f"{roll_url}/v1/chat/completions",
                    json={"relay_session_id": "rs-query-bad-window", "model": "qwen", "messages": [{"role": "user", "content": "hello"}], "stream": False},
                    headers={"Authorization": "Bearer sid-query", "Idempotency-Key": "rollout-query:llm:1"},
                )
                await resp.read()
                assert resp.status == 500
                assert fake["query_calls"] == 2


@pytest.mark.asyncio
async def test_b_failed_task_does_not_block_same_request_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("BRORL_B_DB_PATH", str(tmp_path / "b.sqlite3"))
    monkeypatch.setenv("MOCK_BRO_RESPONSE_CHARS", "32")

    mock_app = mock_brorl_server.create_app()
    async with _serve(mock_app) as mock_url:
        b_app = b_server.create_app()
        b_app["store"].register("rs-retry", mock_url, "sid-retry", ttl=120)
        old_task, reused = b_app["store"].reserve("rs-retry", "rollout-retry:llm:1", "/v1/chat/completions", ttl=120)
        assert reused is False
        b_app["store"].finish(old_task, "failed", None, {"kind": "test", "message": "stale task"})

        async with _serve(b_app) as b_url:
            async with aiohttp.ClientSession() as client:
                sub = await client.post(
                    f"{b_url}/v1/session/submit/rs-retry/v1/chat/completions",
                    json={
                        "method": "POST",
                        "headers": {"Authorization": "Bearer sid-retry"},
                        "body_b64": b_server.b64({"model": "qwen", "messages": [{"role": "user", "content": "hello"}], "stream": False}),
                        "timeout_s": 30,
                    },
                    headers={"Idempotency-Key": "rollout-retry:llm:1"},
                )
                data = await sub.json()
                assert sub.status == 200
                assert data["reused"] is False
                assert data["task_id"] != old_task
                for _ in range(100):
                    qry = await client.get(f"{b_url}/v1/session/query/rs-retry/{data['task_id']}")
                    item = await qry.json()
                    if item.get("terminal"):
                        break
                    await asyncio.sleep(0.02)
                assert item["status"] == "completed"
                assert mock_app["calls"] == 1


@pytest.mark.asyncio
async def test_direct_proxy_routes_model_and_complete_after_session_close(tmp_path, monkeypatch):
    outbox_path = tmp_path / "direct-outbox.sqlite3"
    monkeypatch.setenv("ROLL_PROXY_DEFAULT_BACKEND_MODE", "direct")
    monkeypatch.delenv("ROLL_CALLBACK_RELAY_BASE_URL", raising=False)
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_DB", str(outbox_path))
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_INTERVAL_S", "0.05")

    mock_app = mock_brorl_server.create_app()
    async with _serve(mock_app) as mock_url:
        roll_app = roll_server.create_app()
        async with _serve(roll_app) as roll_url:
            async with aiohttp.ClientSession() as client:
                configured = await client.post(
                    f"{roll_url}/session/configure",
                    json={"backend_mode": "direct", "session_api_key": "sid-direct", "bro_base_url": mock_url},
                )
                assert configured.status == 200

                response = await client.post(
                    f"{roll_url}/v1/chat/completions",
                    json={"model": "qwen", "messages": [{"role": "user", "content": "hello"}], "stream": False},
                    headers={"Authorization": "Bearer sid-direct", "Idempotency-Key": "direct-rollout:llm:1"},
                )
                assert response.status == 200

                queued = await client.post(
                    f"{roll_url}/rl/complete",
                    json={"rollout_id": "direct-rollout", "status": "completed", "reward": 1.0},
                    headers={"Authorization": "Bearer sid-direct", "Idempotency-Key": "direct-rollout:complete"},
                )
                assert queued.status == 200
                closed = await client.post(f"{roll_url}/session/close", json={"session_api_key": "sid-direct"})
                assert closed.status == 200

                for _ in range(100):
                    if mock_app["complete_calls"] == 1:
                        break
                    await asyncio.sleep(0.02)
                assert mock_app["calls"] == 1
                assert mock_app["complete_calls"] == 1
                health = await (await client.get(f"{roll_url}/healthz")).json()
                assert health["default_backend_mode"] == "direct"
                assert health["configured_routes"] == 0
                assert health["outbox_pending"] == 0

    assert outbox_path.stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_direct_complete_outbox_survives_proxy_restart(tmp_path, monkeypatch):
    outbox_path = tmp_path / "restart-outbox.sqlite3"
    upstream_state = {"available": False, "calls": 0, "keys": []}
    upstream = web.Application()

    async def complete(req: web.Request) -> web.Response:
        upstream_state["calls"] += 1
        upstream_state["keys"].append(req.headers.get("Idempotency-Key"))
        if not upstream_state["available"]:
            return web.json_response({"error": "temporary"}, status=503)
        return web.json_response({"ok": True})

    upstream.router.add_post("/rl/complete", complete)
    async with _serve(upstream) as upstream_url:
        monkeypatch.setenv("ROLL_PROXY_DEFAULT_BACKEND_MODE", "direct")
        monkeypatch.delenv("ROLL_CALLBACK_RELAY_BASE_URL", raising=False)
        monkeypatch.setenv("ROLL_PROXY_OUTBOX_DB", str(outbox_path))
        monkeypatch.setenv("ROLL_PROXY_OUTBOX_INTERVAL_S", "0.01")

        first_app = roll_server.create_app()
        async with _serve(first_app) as first_url:
            async with aiohttp.ClientSession() as client:
                configured = await client.post(
                    f"{first_url}/session/configure",
                    json={"backend_mode": "direct", "session_api_key": "sid-restart", "bro_base_url": upstream_url},
                )
                assert configured.status == 200
                queued = await client.post(
                    f"{first_url}/rl/complete",
                    json={"rollout_id": "restart-rollout", "status": "completed", "reward": 1.0},
                    headers={"Authorization": "Bearer sid-restart"},
                )
                assert queued.status == 200
                for _ in range(100):
                    if upstream_state["calls"] >= 1:
                        break
                    await asyncio.sleep(0.01)
                assert upstream_state["calls"] >= 1

        upstream_state["available"] = True
        second_app = roll_server.create_app()
        async with _serve(second_app):
            for _ in range(200):
                if second_app["outbox"].pending_count() == 0:
                    break
                await asyncio.sleep(0.02)
            assert second_app["outbox"].pending_count() == 0

    assert upstream_state["keys"][-1] == "restart-rollout:complete"


@pytest.mark.asyncio
async def test_optional_100_concurrency_large_payload_mock(tmp_path, monkeypatch):
    if os.environ.get("FORWARD_REQUEST_STRESS_100") != "1":
        pytest.skip("set FORWARD_REQUEST_STRESS_100=1 to run the 100-concurrency mock")

    monkeypatch.setenv("BRORL_B_DB_PATH", str(tmp_path / "b.sqlite3"))
    monkeypatch.setenv("ROLL_PROXY_OUTBOX_DB", str(tmp_path / "outbox.sqlite3"))
    monkeypatch.setenv("MOCK_BRO_RESPONSE_CHARS", str(8 * 1024 * 4))

    mock_app = mock_brorl_server.create_app()
    async with _serve(mock_app) as mock_url:
        b_app = b_server.create_app()
        async with _serve(b_app) as b_url:
            monkeypatch.setenv("BRORL_B_INGRESS_BASE_URL", b_url)
            a_app = a_server.create_app()
            async with _serve(a_app) as a_url:
                monkeypatch.setenv("ROLL_CALLBACK_RELAY_BASE_URL", f"{a_url}/brorl")
                monkeypatch.setenv("ROLL_RELAY_SESSION_ID", "rs-stress")
                monkeypatch.setenv("ROLL_PROXY_POLL_INTERVAL_S", "0.02")
                roll_app = roll_server.create_app()
                async with _serve(roll_app) as roll_url:
                    async with aiohttp.ClientSession() as client:
                        await client.post(
                            f"{a_url}/brorl/v1/session/register",
                            json={
                                "relay_session_id": "rs-stress",
                                "bro_base_url": mock_url,
                                "session_api_key": "sid-stress",
                                "rollout_id": "rollout-stress",
                            },
                        )
                        prompt = "p" * (64 * 1024 * 4)

                        async def one(i: int) -> int:
                            resp = await client.post(
                                f"{roll_url}/v1/chat/completions",
                                json={"model": "qwen", "messages": [{"role": "user", "content": prompt}], "stream": False},
                                headers={
                                    "Authorization": "Bearer sid-stress",
                                    "Idempotency-Key": f"rollout-stress:llm:{i}",
                                    "X-Bro-Rollout-Id": "rollout-stress",
                                },
                            )
                            await resp.read()
                            return resp.status

                        statuses = await asyncio.gather(*(one(i) for i in range(100)))
                        assert statuses == [200] * 100
                        assert mock_app["calls"] == 100
