from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from aiohttp import web


def dumps(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


async def healthz(request: web.Request) -> web.Response:
    return web.json_response({"status": "ok", "calls": request.app["calls"]})


async def chat(request: web.Request) -> web.Response:
    body = await request.json()
    if body.get("stream"):
        raise web.HTTPBadRequest(text="streaming disabled")
    request.app["calls"] += 1
    request.app["idempotency_keys"].append(request.headers.get("Idempotency-Key", ""))
    if request.app["delay_s"] > 0:
        await asyncio.sleep(request.app["delay_s"])
    return web.Response(
        text=dumps(
            {
                "id": "mock-chat",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "x" * request.app["response_chars"]},
                        "finish_reason": "stop",
                    }
                ],
            }
        ),
        content_type="application/json",
    )


async def complete(request: web.Request) -> web.Response:
    body = await request.json()
    request.app["complete_calls"] += 1
    request.app["complete_keys"].append(request.headers.get("Idempotency-Key", ""))
    return web.json_response({"ok": True, "rollout_id": body.get("rollout_id")})


def create_app() -> web.Application:
    app = web.Application(client_max_size=256 * 1024 * 1024)
    app["response_chars"] = int(os.environ.get("MOCK_BRO_RESPONSE_CHARS", "1024"))
    app["delay_s"] = float(os.environ.get("MOCK_BRO_DELAY_S", "0"))
    app["calls"] = 0
    app["complete_calls"] = 0
    app["idempotency_keys"] = []
    app["complete_keys"] = []
    app.router.add_get("/healthz", healthz)
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_post("/v1/responses", chat)
    app.router.add_post("/v1/messages", chat)
    app.router.add_post("/v1/messages/count_tokens", chat)
    app.router.add_post("/rl/complete", complete)
    return app

