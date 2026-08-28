from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any

from aiohttp import web


def dumps(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def _token_text(n: int) -> str:
    return " ".join(["resp"] * max(0, n))


async def healthz(req: web.Request) -> web.Response:
    return web.json_response({"status": "ok", **req.app["stats"]})


async def stats(req: web.Request) -> web.Response:
    return web.json_response(dict(req.app["stats"]))


async def chat(req: web.Request) -> web.Response:
    body = await req.json()
    if body.get("stream"):
        raise web.HTTPBadRequest(text="streaming disabled in mock BroRL")
    req.app["stats"]["llm_calls"] += 1
    req.app["stats"]["last_auth_seen"] = bool(req.headers.get("Authorization"))
    req.app["stats"]["last_idempotency_key"] = req.headers.get("Idempotency-Key", "")
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    prompt_chars = sum(len(str(m.get("content", ""))) for m in messages if isinstance(m, dict))
    req.app["stats"]["last_prompt_chars"] = prompt_chars
    req.app["stats"]["max_prompt_chars"] = max(req.app["stats"]["max_prompt_chars"], prompt_chars)
    if req.app["delay_s"] > 0:
        await asyncio.sleep(req.app["delay_s"])
    text = req.app["response_text"]
    return web.Response(
        text=dumps(
            {
                "id": f"mock-bro-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": str(body.get("model") or "mock-qwen"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": int(body.get("mock_prompt_tokens") or 0),
                    "completion_tokens": req.app["response_tokens"],
                    "total_tokens": int(body.get("mock_prompt_tokens") or 0) + req.app["response_tokens"],
                },
            }
        ),
        content_type="application/json",
    )


async def complete(req: web.Request) -> web.Response:
    body = await req.json()
    req.app["stats"]["complete_calls"] += 1
    req.app["stats"]["last_complete_rollout_id"] = str(body.get("rollout_id") or "")
    return web.json_response({"ok": True, "rollout_id": body.get("rollout_id")})


def create_app() -> web.Application:
    response_tokens = int(os.environ.get("MOCK_BRO_RESPONSE_TOKENS", "8192"))
    app = web.Application(client_max_size=int(os.environ.get("MOCK_BRO_CLIENT_MAX_SIZE", str(512 * 1024 * 1024))))
    app["response_tokens"] = response_tokens
    app["response_text"] = _token_text(response_tokens)
    app["delay_s"] = float(os.environ.get("MOCK_BRO_DELAY_S", "0"))
    app["stats"] = {
        "llm_calls": 0,
        "complete_calls": 0,
        "response_tokens": response_tokens,
        "last_auth_seen": False,
        "last_idempotency_key": "",
        "last_prompt_chars": 0,
        "max_prompt_chars": 0,
        "last_complete_rollout_id": "",
    }
    app.router.add_get("/healthz", healthz)
    app.router.add_get("/stats", stats)
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_post("/v1/responses", chat)
    app.router.add_post("/v1/messages", chat)
    app.router.add_post("/v1/messages/count_tokens", chat)
    app.router.add_post("/rl/complete", complete)
    return app


if __name__ == "__main__":
    web.run_app(
        create_app(),
        host=os.environ.get("MOCK_BRO_BIND_HOST", "0.0.0.0"),
        port=int(os.environ.get("MOCK_BRO_BIND_PORT", "18080")),
    )
