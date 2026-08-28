from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import aiohttp
from aiohttp import web

HOP = {"connection", "content-encoding", "content-length", "host", "keep-alive", "te", "trailer", "transfer-encoding", "upgrade"}


def clean(h: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in h.items() if k.lower() not in HOP}


def dumps(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def log(event: str, **fields: Any) -> None:
    print("[a_ingress]", dumps({"event": event, **fields}), file=sys.stderr, flush=True)


def preview(raw: bytes, limit: int = 300) -> str:
    return raw[:limit].decode("utf-8", errors="replace").replace("\n", "\\n")


def target(app: web.Application, path: str) -> str:
    if path.startswith("/brorl/"):
        path = "/" + path[len("/brorl/") :]
    elif path == "/brorl":
        path = "/"
    return app["b_base"].rstrip("/") + path


async def healthz(req: web.Request) -> web.Response:
    return web.json_response({"status": "ok", "b_base": req.app["b_base"]})


async def proxy(req: web.Request) -> web.Response:
    raw = await req.read()
    headers = clean(dict(req.headers))
    req_id = headers.get("Idempotency-Key") or headers.get("X-Request-Id") or headers.get("X-Forward-Request-Id") or ""
    upstream = target(req.app, req.path)
    started = time.monotonic()
    log("proxy_start", request_id=req_id, method=req.method, path=req.path, upstream=upstream, request_bytes=len(raw))
    if req.app["b_api_key"]:
        # Admission key for the external gateway only; this service does not validate it.
        headers["Authorization"] = f"Bearer {req.app['b_api_key']}"
    err = None
    for attempt in range(1, req.app["attempts"] + 1):
        try:
            async with req.app["client"].request(
                req.method,
                upstream,
                data=raw,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=req.app["timeout"]),
            ) as r:
                body = await r.read()
                log(
                    "proxy_response",
                    request_id=req_id,
                    method=req.method,
                    path=req.path,
                    upstream=upstream,
                    attempt=attempt,
                    status=r.status,
                    content_type=r.headers.get("Content-Type", ""),
                    response_bytes=len(body),
                    elapsed_s=round(time.monotonic() - started, 3),
                    body_prefix=preview(body) if r.status >= 400 or not body else "",
                )
                return web.Response(status=r.status, headers=clean(dict(r.headers)), body=body)
        except (aiohttp.ClientError, TimeoutError) as e:
            err = e
            log(
                "proxy_error",
                request_id=req_id,
                method=req.method,
                path=req.path,
                upstream=upstream,
                attempt=attempt,
                error_type=type(e).__name__,
                error=str(e)[:500],
                elapsed_s=round(time.monotonic() - started, 3),
            )
            if attempt >= req.app["attempts"]:
                break
    return web.Response(
        status=502,
        text=dumps({"error": {"type": "a_to_b_transport_error", "message": str(err)[:500]}}),
        content_type="application/json",
    )


def create_app() -> web.Application:
    app = web.Application(client_max_size=int(os.environ.get("BRORL_A_CLIENT_MAX_SIZE", str(256 * 1024 * 1024))))
    app["b_base"] = os.environ.get("BRORL_B_INGRESS_BASE_URL", "http://127.0.0.1:8098").rstrip("/")
    app["b_api_key"] = os.environ.get("BRORL_B_INGRESS_API_KEY", "")
    app["timeout"] = float(os.environ.get("BRORL_A_REQUEST_TIMEOUT_S", "60"))
    app["attempts"] = int(os.environ.get("BRORL_A_MAX_ATTEMPTS", "3"))
    app.router.add_get("/healthz", healthz)
    app.router.add_route("*", "/brorl/{path:.*}", proxy)

    async def startup(app: web.Application) -> None:
        app["client"] = aiohttp.ClientSession()

    async def cleanup(app: web.Application) -> None:
        await app["client"].close()

    app.on_startup.append(startup)
    app.on_cleanup.append(cleanup)
    return app


if __name__ == "__main__":
    web.run_app(create_app(), host=os.environ.get("BRORL_A_BIND_HOST", "0.0.0.0"), port=int(os.environ.get("BRORL_A_BIND_PORT", "8099")))
