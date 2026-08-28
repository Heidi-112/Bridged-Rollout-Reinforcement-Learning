from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import sqlite3
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

HOP = {"connection", "content-encoding", "content-length", "host", "keep-alive", "te", "trailer", "transfer-encoding", "upgrade"}
ALLOWED = ("/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens", "/v1/models", "/v1beta/models/", "/rl/complete")


def dumps(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def log(event: str, **fields: Any) -> None:
    print("[b_relay]", dumps({"event": event, **fields}), file=sys.stderr, flush=True)


def b64(data: bytes | dict[str, Any] | None) -> str | None:
    if data is None:
        return None
    raw = data if isinstance(data, bytes) else dumps(data).encode()
    return base64.b64encode(raw).decode("ascii")


def unb64(x: Any) -> bytes:
    return b"" if not x else base64.b64decode(str(x))


def clean_headers(h: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in h.items() if k.lower() not in HOP}


def rid(headers: dict[str, str]) -> tuple[str, bool]:
    for k in ("Idempotency-Key", "X-Request-Id", "X-Forward-Request-Id"):
        if headers.get(k):
            return headers[k], True
    return f"u-{uuid.uuid4().hex}", False


def stream(body: Any) -> bool:
    return isinstance(body, dict) and body.get("stream") is True


class Store:
    def __init__(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self.lock, self.db:
            self.db.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS sessions (
                  relay_session_id TEXT PRIMARY KEY, bro_base_url TEXT NOT NULL,
                  session_api_key TEXT NOT NULL, state TEXT NOT NULL,
                  expires_at REAL NOT NULL, complete_until REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tasks (
                  task_id TEXT PRIMARY KEY, relay_session_id TEXT NOT NULL,
                  request_id TEXT NOT NULL, path TEXT NOT NULL, status TEXT NOT NULL,
                  response_json TEXT, error_json TEXT, acked INTEGER NOT NULL DEFAULT 0,
                  created_at REAL NOT NULL, updated_at REAL NOT NULL, expires_at REAL NOT NULL,
                  UNIQUE(relay_session_id, request_id)
                );
                """
            )

    def register(self, rsid: str, bro: str, sid: str, ttl: float) -> None:
        t = time.time()
        with self.lock, self.db:
            self.db.execute(
                """
                INSERT INTO sessions VALUES (?, ?, ?, 'open', ?, ?)
                ON CONFLICT(relay_session_id) DO UPDATE SET
                bro_base_url=excluded.bro_base_url, session_api_key=excluded.session_api_key,
                state='open', expires_at=excluded.expires_at, complete_until=excluded.complete_until
                """,
                (rsid, bro.rstrip("/"), sid, t + ttl, t + ttl),
            )

    def close(self, rsid: str, ttl: float) -> bool:
        with self.lock, self.db:
            cur = self.db.execute(
                "UPDATE sessions SET state='closing', complete_until=MAX(complete_until, ?) WHERE relay_session_id=?",
                (time.time() + ttl, rsid),
            )
            return cur.rowcount > 0

    def session(self, rsid: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM sessions WHERE relay_session_id=?", (rsid,)).fetchone()
        return dict(row) if row else None

    def reserve(self, rsid: str, req: str, path: str, ttl: float) -> tuple[str, bool]:
        t = time.time()
        with self.lock, self.db:
            # Sync from remediation plan: failed relay tasks must not block a later
            # retry with the same business request id after B restart or transport loss.
            self.db.execute("DELETE FROM tasks WHERE relay_session_id=? AND request_id=? AND status='failed'", (rsid, req))
            row = self.db.execute(
                "SELECT task_id FROM tasks WHERE relay_session_id=? AND request_id=? AND status!='failed' AND expires_at>?",
                (rsid, req, t),
            ).fetchone()
            if row:
                return row["task_id"], True
            task = f"bt-{uuid.uuid4().hex}"
            self.db.execute(
                "INSERT INTO tasks(task_id,relay_session_id,request_id,path,status,created_at,updated_at,expires_at) VALUES(?,?,?,?,?,?,?,?)",
                (task, rsid, req, path, "running", t, t, t + ttl),
            )
            return task, False

    def finish(self, task: str, status: str, response: dict[str, Any] | None, error: dict[str, Any] | None) -> None:
        with self.lock, self.db:
            self.db.execute(
                "UPDATE tasks SET status=?, response_json=?, error_json=?, updated_at=? WHERE task_id=?",
                (status, dumps(response) if response else None, dumps(error) if error else None, time.time(), task),
            )

    def task(self, rsid: str, task: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM tasks WHERE relay_session_id=? AND task_id=? AND expires_at>?", (rsid, task, time.time())).fetchone()
        if not row:
            return None
        x = dict(row)
        x["response"] = json.loads(x.pop("response_json")) if x["response_json"] else None
        x["error"] = json.loads(x.pop("error_json")) if x["error_json"] else None
        x["terminal"] = x["status"] in {"completed", "failed"}
        return x

    def ack(self, rsid: str, task: str) -> bool:
        with self.lock, self.db:
            cur = self.db.execute("UPDATE tasks SET acked=1 WHERE relay_session_id=? AND task_id=?", (rsid, task))
            return cur.rowcount > 0

    def fail_stale_running(self) -> None:
        with self.lock, self.db:
            # Sync from remediation plan: a B-process restart cannot recover in-memory
            # worker tasks. Delete stale running rows so retry with the same request id
            # can immediately reserve fresh work instead of waiting for task_ttl.
            self.db.execute(
                """
                DELETE FROM tasks
                WHERE status='running'
                """,
            )

    def sweep(self) -> None:
        t = time.time()
        with self.lock, self.db:
            self.db.execute("DELETE FROM tasks WHERE expires_at<? AND acked=1", (t,))
            self.db.execute("DELETE FROM sessions WHERE expires_at<? AND complete_until<?", (t, t))

    def stats(self) -> dict[str, int]:
        return {
            "sessions": self.db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0],
            "running": self.db.execute("SELECT COUNT(*) FROM tasks WHERE status='running'").fetchone()[0],
            "unacked": self.db.execute("SELECT COUNT(*) FROM tasks WHERE status='completed' AND acked=0").fetchone()[0],
        }


def path_ok(path: str) -> str:
    p = "/" + path.lstrip("/")
    if not p.startswith(ALLOWED):
        raise web.HTTPBadRequest(text=f"path is not allowed: {p}")
    return p


async def call_bro(app: web.Application, route: dict[str, Any], method: str, path: str, headers: dict[str, str], body: bytes, timeout: float) -> dict[str, Any]:
    headers = clean_headers(headers)
    headers["Authorization"] = f"Bearer {route['session_api_key']}"
    req_id, _ = rid(headers)
    url = f"{route['bro_base_url'].rstrip('/')}{path}"
    started = time.monotonic()
    log("call_bro_start", request_id=req_id, method=method, path=path, bro_base_url=route["bro_base_url"], request_bytes=len(body), timeout_s=timeout)
    async with app["client"].request(method, f"{route['bro_base_url'].rstrip('/')}{path}", data=body, headers=headers, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
        raw = await r.read()
        log(
            "call_bro_response",
            request_id=req_id,
            method=method,
            path=path,
            status=r.status,
            response_bytes=len(raw),
            elapsed_s=round(time.monotonic() - started, 3),
        )
        return {"status": r.status, "headers": clean_headers(dict(r.headers)), "body_b64": b64(raw)}


async def run_task(app: web.Application, task: str, route: dict[str, Any], method: str, path: str, headers: dict[str, str], body: bytes, timeout: float) -> None:
    try:
        app["store"].finish(task, "completed", await call_bro(app, route, method, path, headers, body, timeout), None)
    except Exception as e:
        req_id, _ = rid(headers)
        log("call_bro_error", request_id=req_id, task_id=task, path=path, error_type=type(e).__name__, error=str(e)[:500])
        app["store"].finish(task, "failed", None, {"kind": type(e).__name__, "message": str(e)[:500]})


async def healthz(req: web.Request) -> web.Response:
    return web.json_response({"status": "ok", **req.app["store"].stats()})


async def models(req: web.Request) -> web.Response:
    return web.json_response({"object": "list", "data": []})


async def register(req: web.Request) -> web.Response:
    body = await req.json()
    rsid = str(body.get("relay_session_id") or body.get("rollout_id") or f"rs-{uuid.uuid4().hex}")
    bro, sid = str(body.get("bro_base_url") or ""), str(body.get("session_api_key") or "")
    if not bro or not sid:
        raise web.HTTPBadRequest(text="bro_base_url and session_api_key are required")
    ttl = float(body.get("ttl_seconds") or body.get("ttl_s") or req.app["session_ttl"])
    req.app["store"].register(rsid, bro, sid, ttl)
    log("register", relay_session_id=rsid, bro_base_url=bro, sid_sha=hashlib.sha256(sid.encode()).hexdigest()[:12], ttl_s=ttl)
    return web.json_response({"registered": True, "relay_session_id": rsid})


async def close(req: web.Request) -> web.Response:
    body = await req.json()
    rsid = str(body.get("relay_session_id") or "")
    ok = req.app["store"].close(rsid, float(body.get("complete_ack_ttl_seconds") or req.app["complete_ttl"]))
    return web.json_response({"closed": ok})


async def submit(req: web.Request) -> web.Response:
    rsid, path = req.match_info["relay_session_id"], path_ok(req.match_info["path"])
    started = time.monotonic()
    route = req.app["store"].session(rsid)
    if not route:
        log("submit_missing_session", relay_session_id=rsid, path=path)
        raise web.HTTPNotFound(text="relay session not found")
    if path == "/rl/complete" and float(route["complete_until"]) < time.time():
        raise web.HTTPGone(text="relay session complete window expired")
    if route["state"] != "open" and path != "/rl/complete":
        raise web.HTTPGone(text="relay session is closed")
    body = await req.json()
    headers = {str(k): str(v) for k, v in (body.get("headers") or {}).items()} if isinstance(body.get("headers"), dict) else {}
    for k in ("Idempotency-Key", "X-Request-Id", "X-Forward-Request-Id"):
        if req.headers.get(k):
            headers[k] = req.headers[k]
    req_id, explicit = rid(headers)
    if not explicit:
        req_id = f"u-{uuid.uuid4().hex}"
    raw = unb64(body.get("body_b64"))
    log("submit_start", relay_session_id=rsid, request_id=req_id, path=path, request_bytes=len(raw), timeout_s=float(body.get("timeout_s") or req.app["timeout"]))
    try:
        if stream(json.loads(raw.decode())):
            raise web.HTTPBadRequest(text="streaming requests are disabled")
    except web.HTTPException:
        raise
    except Exception:
        pass
    task, reused = req.app["store"].reserve(rsid, req_id, path, req.app["task_ttl"])
    log("submit_reserved", relay_session_id=rsid, request_id=req_id, path=path, task_id=task, reused=reused, elapsed_s=round(time.monotonic() - started, 3))
    if not reused:
        asyncio.create_task(run_task(req.app, task, route, str(body.get("method") or "POST").upper(), path, {**headers, "Idempotency-Key": req_id}, raw, float(body.get("timeout_s") or req.app["timeout"])))
    return web.json_response({"request_id": req_id, "task_id": task, "status": "running", "reused": reused})


async def query(req: web.Request) -> web.Response:
    item = req.app["store"].task(req.match_info["relay_session_id"], req.match_info["task_id"])
    if not item:
        log("query_missing_task", relay_session_id=req.match_info["relay_session_id"], task_id=req.match_info["task_id"])
        raise web.HTTPNotFound(text="task not found")
    if item["terminal"]:
        log("query_terminal", relay_session_id=req.match_info["relay_session_id"], task_id=req.match_info["task_id"], request_id=item["request_id"], status=item["status"], acked=item["acked"])
    return web.json_response({"request_id": item["request_id"], "task_id": item["task_id"], "status": item["status"], "terminal": item["terminal"], "response": item["response"], "error": item["error"]})


async def ack(req: web.Request) -> web.Response:
    acked = req.app["store"].ack(req.match_info["relay_session_id"], req.match_info["task_id"])
    log("ack", relay_session_id=req.match_info["relay_session_id"], task_id=req.match_info["task_id"], acked=acked)
    return web.json_response({"acked": acked})


def create_app() -> web.Application:
    app = web.Application(client_max_size=int(os.environ.get("BRORL_B_CLIENT_MAX_SIZE", str(256 * 1024 * 1024))))
    app["store"] = Store(os.environ.get("BRORL_B_DB_PATH", "./b_relay.sqlite3"))
    app["timeout"] = float(os.environ.get("BRORL_B_REQUEST_TIMEOUT_S", "240"))
    app["session_ttl"] = float(os.environ.get("BRORL_B_SESSION_TTL_S", "7200"))
    app["complete_ttl"] = float(os.environ.get("BRORL_B_COMPLETE_TTL_S", "1800"))
    app["task_ttl"] = float(os.environ.get("BRORL_B_TASK_TTL_S", "1800"))
    app.router.add_get("/healthz", healthz)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/session/register", register)
    app.router.add_post("/v1/session/close", close)
    app.router.add_post("/v1/session/submit/{relay_session_id}/{path:.*}", submit)
    app.router.add_get("/v1/session/query/{relay_session_id}/{task_id}", query)
    app.router.add_post("/v1/session/ack/{relay_session_id}/{task_id}", ack)

    async def startup(app: web.Application) -> None:
        app["store"].fail_stale_running()
        app["client"] = aiohttp.ClientSession()
        app["sweeper"] = asyncio.create_task(sweeper(app))

    async def cleanup(app: web.Application) -> None:
        app["sweeper"].cancel()
        await app["client"].close()

    app.on_startup.append(startup)
    app.on_cleanup.append(cleanup)
    return app


async def sweeper(app: web.Application) -> None:
    while True:
        app["store"].sweep()
        await asyncio.sleep(float(os.environ.get("BRORL_B_SWEEP_INTERVAL_S", "60")))


if __name__ == "__main__":
    web.run_app(create_app(), host=os.environ.get("BRORL_B_BIND_HOST", "0.0.0.0"), port=int(os.environ.get("BRORL_B_BIND_PORT", "8098")))
