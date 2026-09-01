from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import sqlite3
import sys
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

HOP = {"connection", "content-encoding", "content-length", "host", "keep-alive", "te", "trailer", "transfer-encoding", "upgrade"}
RETRYABLE_GATEWAY_4XX = {408, 425, 429, 499}


def dumps(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def b64(x: bytes | dict[str, Any] | None) -> str | None:
    if x is None:
        return None
    raw = x if isinstance(x, bytes) else dumps(x).encode()
    return base64.b64encode(raw).decode("ascii")


def unb64(x: Any) -> bytes:
    return b"" if not x else base64.b64decode(str(x))


def clean(h: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in h.items() if k.lower() not in HOP}


def sid(headers: dict[str, str]) -> str:
    auth = headers.get("Authorization") or headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return headers.get("X-Api-Key") or headers.get("x-api-key") or ""


def streaming(body: Any) -> bool:
    return isinstance(body, dict) and body.get("stream") is True


def log(event: str, **fields: Any) -> None:
    safe = {"event": event, **fields}
    print("[roll_proxy]", dumps(safe), file=sys.stderr, flush=True)


def route_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def preview(raw: bytes, limit: int = 300) -> str:
    return raw[:limit].decode("utf-8", errors="replace").replace("\n", "\\n")


class TerminalSubmitError(RuntimeError):
    def __init__(self, status: int, body: Any) -> None:
        super().__init__(f"submit failed {status}: {body}")
        self.status = status


def submit_retry_delay(attempt: int) -> float:
    return min(4.0, 0.5 * (2 ** max(0, attempt - 1)))


class Outbox:
    def __init__(self, path: str) -> None:
        db_path = Path(path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        db_path.touch(mode=0o600, exist_ok=True)
        db_path.chmod(0o600)
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self.db:
            self.db.execute(
                """
                CREATE TABLE IF NOT EXISTS complete_outbox (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  relay_session_id TEXT NOT NULL, rollout_id TEXT NOT NULL,
                  idempotency_key TEXT NOT NULL UNIQUE, body_json TEXT NOT NULL,
                  backend_json TEXT NOT NULL DEFAULT '',
                  done INTEGER NOT NULL DEFAULT 0, retry_count INTEGER NOT NULL DEFAULT 0,
                  next_retry_at REAL NOT NULL, last_error TEXT
                )
                """
            )
            columns = {r[1] for r in self.db.execute("PRAGMA table_info(complete_outbox)").fetchall()}
            if "backend_json" not in columns:
                self.db.execute("ALTER TABLE complete_outbox ADD COLUMN backend_json TEXT NOT NULL DEFAULT ''")

    def enqueue(self, route_id: str, rollout: str, body: dict[str, Any], backend: dict[str, Any] | None = None) -> None:
        idem = f"{rollout}:complete"
        with self.db:
            self.db.execute(
                """
                INSERT INTO complete_outbox(relay_session_id,rollout_id,idempotency_key,body_json,backend_json,next_retry_at)
                VALUES(?,?,?,?,?,?)
                ON CONFLICT(idempotency_key) DO UPDATE SET body_json=excluded.body_json,backend_json=excluded.backend_json,next_retry_at=MIN(next_retry_at,excluded.next_retry_at)
                """,
                (route_id, rollout, idem, dumps(body), dumps(backend or {}), time.time()),
            )

    def due(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.db.execute("SELECT * FROM complete_outbox WHERE done=0 AND next_retry_at<=? ORDER BY id LIMIT 32", (time.time(),)).fetchall()]

    def done(self, row_id: int) -> None:
        with self.db:
            self.db.execute("UPDATE complete_outbox SET done=1 WHERE id=?", (row_id,))

    def error(self, row_id: int, err: str, retry: int) -> None:
        delay = min(60.0, 0.5 * (2 ** min(retry, 7)))
        with self.db:
            self.db.execute("UPDATE complete_outbox SET retry_count=?,next_retry_at=?,last_error=? WHERE id=?", (retry, time.time() + delay, err[:500], row_id))

    def pending_count(self) -> int:
        row = self.db.execute("SELECT COUNT(*) FROM complete_outbox WHERE done=0").fetchone()
        return int(row[0]) if row is not None else 0

    def close(self) -> None:
        self.db.close()


def route_id(app: web.Application, headers: dict[str, str], body: dict[str, Any] | None) -> str:
    s = sid(headers)
    if s and s in app["sid_routes"]:
        return s
    if body and body.get("relay_session_id"):
        relay_session_id = str(body["relay_session_id"])
        return str(app["relay_sid_routes"].get(relay_session_id) or relay_session_id)
    if app["default_rsid"]:
        return str(app["relay_sid_routes"].get(app["default_rsid"]) or app["default_rsid"])
    raise web.HTTPBadRequest(text="missing session mapping; call /session/configure before agent traffic")


def route_config(app: web.Application, route: str) -> dict[str, Any]:
    cfg = app["routes"].get(route)
    if cfg:
        return cfg
    if app["default_backend_mode"] == "relay":
        return {"mode": "relay", "relay_session_id": route}
    raise web.HTTPBadRequest(text="session route is not configured")


async def direct_wait(app: web.Application, cfg: dict[str, Any], path: str, req_id: str, body: dict[str, Any], timeout: float, headers: dict[str, str]) -> dict[str, Any]:
    base = str(cfg["bro_base_url"]).rstrip("/")
    headers = dict(headers)
    if cfg.get("route_id") and "Authorization" not in headers and "authorization" not in headers:
        headers["Authorization"] = f"Bearer {cfg['route_id']}"
    started = time.monotonic()
    log("direct_start", request_id=req_id, route_hash=route_hash(str(cfg.get("route_id") or "")), path=path, timeout_s=timeout)
    async with app["client"].post(f"{base}/{path.lstrip('/')}", json=body, headers=headers, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
        raw = await r.read()
        log("direct_done", request_id=req_id, route_hash=route_hash(str(cfg.get("route_id") or "")), path=path, status=r.status, response_bytes=len(raw), elapsed_s=round(time.monotonic() - started, 3))
        return {"status": r.status, "headers": dict(r.headers), "body_b64": b64(raw)}


async def relay_wait(app: web.Application, rs: str, path: str, req_id: str, body: dict[str, Any], timeout: float, headers: dict[str, str]) -> dict[str, Any]:
    base = app["relay_base"].rstrip("/")
    payload = {"method": "POST", "headers": headers, "body_b64": b64(body), "timeout_s": timeout}
    sub = None
    submit_error = None
    started = time.monotonic()
    log("submit_start", request_id=req_id, relay_session_id=rs, path=path, timeout_s=timeout)
    for attempt in range(1, app["submit_attempts"] + 1):
        try:
            async with app["client"].post(f"{base}/v1/session/submit/{rs}/{path.lstrip('/')}", json=payload, headers={"Idempotency-Key": req_id}) as r:
                raw = await r.read()
                try:
                    if not raw:
                        raise ValueError("empty submit response body")
                    sub = json.loads(raw.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as e:
                    log(
                        "submit_parse_error",
                        request_id=req_id,
                        relay_session_id=rs,
                        path=path,
                        attempt=attempt,
                        status=r.status,
                        content_type=r.headers.get("Content-Type", ""),
                        response_bytes=len(raw),
                        body_prefix=preview(raw),
                        error_type=type(e).__name__,
                        error=str(e)[:300],
                    )
                    if 400 <= r.status < 500 and r.status not in RETRYABLE_GATEWAY_4XX:
                        raise TerminalSubmitError(r.status, {"error": "non_json_submit_response", "status": r.status, "body_prefix": preview(raw, 120)})
                    raise RuntimeError(f"submit non-json response status={r.status} bytes={len(raw)}") from e
                log(
                    "submit_response",
                    request_id=req_id,
                    relay_session_id=rs,
                    path=path,
                    attempt=attempt,
                    status=r.status,
                    body_type=type(sub).__name__,
                    response_bytes=len(raw),
                )
                if not isinstance(sub, dict):
                    log(
                        "submit_parse_error",
                        request_id=req_id,
                        relay_session_id=rs,
                        path=path,
                        attempt=attempt,
                        status=r.status,
                        content_type=r.headers.get("Content-Type", ""),
                        response_bytes=len(raw),
                        body_prefix=preview(raw),
                        error_type="UnexpectedJsonType",
                        error=f"expected dict, got {type(sub).__name__}",
                    )
                    if 400 <= r.status < 500 and r.status not in RETRYABLE_GATEWAY_4XX:
                        raise TerminalSubmitError(r.status, {"error": "unexpected_submit_json_type", "status": r.status, "body_type": type(sub).__name__})
                    raise RuntimeError(f"submit unexpected json type status={r.status} type={type(sub).__name__}")
                if r.status >= 400:
                    # B business 4xx normally means a bad/closed relay route, but
                    # gateway-style 4xx can be transient under load.
                    if 400 <= r.status < 500 and r.status not in RETRYABLE_GATEWAY_4XX:
                        raise TerminalSubmitError(r.status, sub)
                    raise RuntimeError(f"submit failed {r.status}: {sub}")
                break
        except TerminalSubmitError:
            raise
        except (aiohttp.ClientError, TimeoutError, RuntimeError) as e:
            submit_error = e
            log("submit_error", request_id=req_id, relay_session_id=rs, path=path, attempt=attempt, error_type=type(e).__name__, error=str(e)[:300])
            if attempt >= app["submit_attempts"]:
                raise
            await asyncio.sleep(submit_retry_delay(attempt))
    if sub is None:
        raise RuntimeError(f"submit failed: {submit_error}")
    task = sub["task_id"]
    log("submit_ok", request_id=req_id, relay_session_id=rs, path=path, task_id=task, reused=bool(sub.get("reused")))
    deadline = time.monotonic() + timeout
    polls = 0
    query_parse_errors = 0
    while time.monotonic() < deadline:
        await asyncio.sleep(app["poll"])
        try:
            async with app["client"].get(f"{base}/v1/session/query/{rs}/{task}") as r:
                raw = await r.read()
                polls += 1
                try:
                    data = json.loads(raw.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as e:
                    log(
                        "query_parse_error",
                        request_id=req_id,
                        relay_session_id=rs,
                        task_id=task,
                        poll=polls,
                        http_status=r.status,
                        content_type=r.headers.get("Content-Type", ""),
                        response_bytes=len(raw),
                        body_prefix=preview(raw),
                        error_type=type(e).__name__,
                        error=str(e)[:300],
                        consecutive_errors=query_parse_errors + 1,
                    )
                    query_parse_errors += 1
                    if 400 <= r.status < 500 and r.status not in RETRYABLE_GATEWAY_4XX:
                        raise RuntimeError(f"query non-json terminal status={r.status}")
                    if query_parse_errors >= app["query_parse_error_limit"]:
                        raise RuntimeError(f"query non-json response limit exceeded status={r.status} errors={query_parse_errors}")
                    continue
                query_parse_errors = 0
                if data.get("terminal") or polls == 1 or polls % 50 == 0:
                    log(
                        "query_response",
                        request_id=req_id,
                        relay_session_id=rs,
                        task_id=task,
                        poll=polls,
                        http_status=r.status,
                        task_status=data.get("status") if isinstance(data, dict) else None,
                        terminal=bool(isinstance(data, dict) and data.get("terminal")),
                    )
        except (aiohttp.ClientError, TimeoutError) as e:
            polls += 1
            log("query_error", request_id=req_id, relay_session_id=rs, task_id=task, poll=polls, error_type=type(e).__name__, error=str(e)[:300])
            continue
        if data.get("terminal"):
            try:
                async with app["client"].post(f"{base}/v1/session/ack/{rs}/{task}", json={"request_id": req_id}) as ack:
                    ack_body = await ack.read()
                    log("ack_response", request_id=req_id, relay_session_id=rs, task_id=task, status=ack.status, response_bytes=len(ack_body))
            except (aiohttp.ClientError, TimeoutError) as e:
                log("ack_error", request_id=req_id, relay_session_id=rs, task_id=task, error_type=type(e).__name__, error=str(e)[:300])
                pass
            if data.get("status") != "completed":
                log("task_failed", request_id=req_id, relay_session_id=rs, task_id=task, error=data.get("error"))
                raise RuntimeError(f"relay task failed: {data.get('error')}")
            response = data["response"]
            body_b64 = response.get("body_b64") if isinstance(response, dict) else None
            log(
                "return_response",
                request_id=req_id,
                relay_session_id=rs,
                task_id=task,
                response_status=response.get("status") if isinstance(response, dict) else None,
                body_b64_chars=len(body_b64 or ""),
                elapsed_s=round(time.monotonic() - started, 3),
            )
            return data["response"]
    log("submit_wait_timeout", request_id=req_id, relay_session_id=rs, path=path, task_id=task, polls=polls, elapsed_s=round(time.monotonic() - started, 3))
    raise TimeoutError(req_id)


async def submit_wait(
    app: web.Application,
    route: str,
    path: str,
    req_id: str,
    body: dict[str, Any],
    timeout: float,
    headers: dict[str, str],
    cfg_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = cfg_override or route_config(app, route)
    if cfg.get("mode") == "direct":
        return await direct_wait(app, cfg, path, req_id, body, timeout, headers)
    return await relay_wait(app, str(cfg.get("relay_session_id") or route), path, req_id, body, timeout, headers)


async def vendor(req: web.Request) -> web.Response:
    body = await req.json()
    if streaming(body):
        raise web.HTTPBadRequest(text="streaming is disabled")
    rollout = str(req.headers.get("X-Bro-Rollout-Id") or body.get("rollout_id") or "rollout")
    req.app["seq"] += 1
    req_id = req.headers.get("Idempotency-Key") or f"{rollout}:llm:{req.app['seq']}:{uuid.uuid4().hex}"
    route = route_id(req.app, dict(req.headers), body)
    log("vendor_start", request_id=req_id, route_hash=route_hash(route), path="/" + req.match_info["path"].lstrip("/"))
    try:
        response = await submit_wait(req.app, route, "/" + req.match_info["path"].lstrip("/"), req_id, body, req.app["timeout"], clean(dict(req.headers)))
    except Exception as e:
        log("vendor_error", request_id=req_id, route_hash=route_hash(route), error_type=type(e).__name__, error=str(e)[:500])
        raise
    raw = unb64(response.get("body_b64"))
    log("vendor_done", request_id=req_id, route_hash=route_hash(route), status=int(response["status"]), response_bytes=len(raw))
    return web.Response(status=int(response["status"]), headers=clean(response.get("headers") or {}), body=raw)


async def configure(req: web.Request) -> web.Response:
    body = await req.json()
    session_api_key = str(body["session_api_key"])
    mode = str(body.get("backend_mode") or body.get("mode") or "relay").strip().lower()
    if mode not in {"relay", "direct"}:
        raise web.HTTPBadRequest(text="backend_mode must be relay or direct")
    route = session_api_key
    if mode == "relay":
        relay_session_id = str(body["relay_session_id"])
        req.app["relay_sid_routes"][relay_session_id] = route
        cfg = {"mode": "relay", "relay_session_id": relay_session_id, "route_id": route}
    else:
        bro_base_url = str(body.get("bro_base_url") or "").rstrip("/")
        if not bro_base_url:
            raise web.HTTPBadRequest(text="bro_base_url is required for direct backend")
        cfg = {"mode": "direct", "bro_base_url": bro_base_url, "route_id": route}
    req.app["sid_routes"][session_api_key] = route
    req.app["routes"][route] = cfg
    log("configure", route_hash=route_hash(route), backend_mode=mode, relay_session_id=cfg.get("relay_session_id"), bro_base_url=cfg.get("bro_base_url"))
    return web.json_response({"ok": True})


async def close_session(req: web.Request) -> web.Response:
    body = await req.json()
    session_api_key = str(body.get("session_api_key") or sid(dict(req.headers)) or "")
    if not session_api_key:
        raise web.HTTPBadRequest(text="session_api_key is required")
    route = req.app["sid_routes"].pop(session_api_key, session_api_key)
    removed = req.app["routes"].pop(route, None) is not None
    stale_relay_ids = [key for key, value in req.app["relay_sid_routes"].items() if value == route]
    for relay_session_id in stale_relay_ids:
        req.app["relay_sid_routes"].pop(relay_session_id, None)
    log("session_close", route_hash=route_hash(route), removed=removed, relay_routes_removed=len(stale_relay_ids))
    return web.json_response({"closed": removed})


async def complete(req: web.Request) -> web.Response:
    body = await req.json()
    rollout = str(body.get("rollout_id") or "")
    if not rollout:
        raise web.HTTPBadRequest(text="rollout_id is required")
    route = route_id(req.app, dict(req.headers), body)
    req.app["outbox"].enqueue(route, rollout, body, route_config(req.app, route))
    log("complete_queued", route_hash=route_hash(route), rollout_id=rollout)
    return web.json_response({"queued": True})


def _status_from_error(exc: Exception) -> int | None:
    if isinstance(exc, TerminalSubmitError):
        return exc.status
    text = str(exc)
    for marker in ("submit failed 400", "submit failed 404", "submit failed 409", "submit failed 410"):
        if marker in text:
            return int(marker[-3:])
    return None


async def outbox_loop(app: web.Application) -> None:
    while True:
        for row in app["outbox"].due():
            body = json.loads(row["body_json"])
            backend = json.loads(row["backend_json"]) if row.get("backend_json") else None
            try:
                response = await submit_wait(
                    app,
                    row["relay_session_id"],
                    "/rl/complete",
                    row["idempotency_key"],
                    body,
                    app["complete_timeout"],
                    {"Idempotency-Key": row["idempotency_key"]},
                    cfg_override=backend,
                )
                status = int(response["status"])
                if status < 300:
                    app["outbox"].done(row["id"])
                elif status in {400, 404, 409, 410}:
                    app["outbox"].error(row["id"], f"terminal status {status}", row["retry_count"])
                    app["outbox"].done(row["id"])
                else:
                    app["outbox"].error(row["id"], f"status {status}", row["retry_count"] + 1)
            except Exception as e:
                if _status_from_error(e) in {400, 404, 409, 410}:
                    app["outbox"].error(row["id"], str(e), row["retry_count"])
                    app["outbox"].done(row["id"])
                else:
                    app["outbox"].error(row["id"], str(e), row["retry_count"] + 1)
        await asyncio.sleep(app["outbox_interval"])


async def healthz(req: web.Request) -> web.Response:
    return web.json_response(
        {
            "status": "ok",
            "default_backend_mode": req.app["default_backend_mode"],
            "relay_configured": bool(req.app["relay_base"]),
            "configured_routes": len(req.app["routes"]),
            "outbox_pending": req.app["outbox"].pending_count(),
        }
    )


async def models(req: web.Request) -> web.Response:
    return web.json_response({"object": "list", "data": []})


def create_app() -> web.Application:
    app = web.Application(client_max_size=int(os.environ.get("ROLL_PROXY_CLIENT_MAX_SIZE", str(256 * 1024 * 1024))))
    app["relay_base"] = os.environ.get("ROLL_CALLBACK_RELAY_BASE_URL", "").rstrip("/")
    configured_default = os.environ.get("ROLL_PROXY_DEFAULT_BACKEND_MODE")
    default_backend_mode = (configured_default or ("relay" if app["relay_base"] else "direct")).strip().lower()
    if default_backend_mode not in {"direct", "relay"}:
        raise RuntimeError("ROLL_PROXY_DEFAULT_BACKEND_MODE must be direct or relay")
    app["default_backend_mode"] = default_backend_mode
    if default_backend_mode == "relay" and not app["relay_base"]:
        raise RuntimeError("relay default backend requires ROLL_CALLBACK_RELAY_BASE_URL")
    app["default_rsid"] = os.environ.get("ROLL_RELAY_SESSION_ID", "")
    app["timeout"] = float(os.environ.get("ROLL_PROXY_REQUEST_TIMEOUT_S", "240"))
    app["complete_timeout"] = float(os.environ.get("ROLL_PROXY_COMPLETE_TIMEOUT_S", "60"))
    app["poll"] = float(os.environ.get("ROLL_PROXY_POLL_INTERVAL_S", "0.2"))
    app["outbox_interval"] = float(os.environ.get("ROLL_PROXY_OUTBOX_INTERVAL_S", "0.5"))
    app["submit_attempts"] = int(os.environ.get("ROLL_PROXY_SUBMIT_ATTEMPTS", "5"))
    app["query_parse_error_limit"] = int(os.environ.get("ROLL_PROXY_QUERY_PARSE_ERROR_LIMIT", "30"))
    app["sid_routes"], app["relay_sid_routes"], app["routes"], app["seq"] = {}, {}, {}, 0
    app["outbox"] = Outbox(os.environ.get("ROLL_PROXY_OUTBOX_DB", "./complete_outbox.sqlite3"))
    app.router.add_get("/healthz", healthz)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/session/configure", configure)
    app.router.add_post("/session/close", close_session)
    app.router.add_post("/rl/complete", complete)
    app.router.add_post("/{path:.*}", vendor)

    async def startup(app: web.Application) -> None:
        app["client"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=app["timeout"] + 30))
        app["outbox_task"] = asyncio.create_task(outbox_loop(app))

    async def cleanup(app: web.Application) -> None:
        app["outbox_task"].cancel()
        with suppress(asyncio.CancelledError):
            await app["outbox_task"]
        await app["client"].close()
        app["outbox"].close()

    app.on_startup.append(startup)
    app.on_cleanup.append(cleanup)
    return app


if __name__ == "__main__":
    web.run_app(create_app(), host=os.environ.get("ROLL_PROXY_BIND_HOST", "127.0.0.1"), port=int(os.environ.get("ROLL_PROXY_BIND_PORT", "8080")))
