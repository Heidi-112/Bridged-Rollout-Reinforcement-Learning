from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from aiohttp import web

from slime.agent.adapters.common import json_arguments
from slime.agent.parsing import parse_model_output

from .detection import APIType, detect_api, extract_model
from .reward_api import handle_complete, handle_finish, handle_set_reward
from .routes import SessionRegistry, sid_hash
from .sglang_client import generate_turn, install_sglang_url, render_chat_prompt_ids
from .transform import AnthropicTransformer, GoogleTransformer, OpenAIChatTransformer, OpenAIResponsesTransformer

logger = logging.getLogger(__name__)


def _sid_from_headers(headers: Any, body: dict[str, Any]) -> str:
    auth = headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    for key in ("X-Api-Key", "x-api-key", "X-Goog-Api-Key", "x-goog-api-key"):
        if headers.get(key):
            return headers[key].strip()
    metadata = body.get("metadata")
    if isinstance(metadata, dict) and metadata.get("session_id"):
        return str(metadata["session_id"])
    if body.get("user"):
        return str(body["user"])
    return ""


def _request_identity(request: web.Request) -> tuple[str, bool]:
    explicit = (
        request.headers.get("Idempotency-Key")
        or request.headers.get("X-Request-Id")
        or request.headers.get("X-Forward-Request-Id")
    )
    if explicit:
        return str(explicit), True
    # Sync from BroRL network-retry design: BroRL must not infer business
    # idempotency from body hashes. Without an explicit request identity from
    # the ROLL-side transport proxy, every request is a fresh model call.
    return f"implicit-{uuid.uuid4().hex}", False


def _metadata_from_request(request: web.Request, body: dict[str, Any]) -> dict[str, Any]:
    metadata = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
    out: dict[str, Any] = {}
    fields = {
        "harness_type": "X-Bro-Harness-Type",
        "agent_family": "X-Bro-Agent-Family",
        "turn_kind": "X-Bro-Turn-Kind",
        "rollout_id": "X-Bro-Rollout-Id",
        "task_name": "X-Bro-Task-Name",
        "task_format": "X-Bro-Task-Format",
    }
    for key, header in fields.items():
        value = request.headers.get(header) or metadata.get(key)
        if value is not None:
            out[key] = str(value)
    return out


class TransformManager:
    def __init__(self, model_served: str) -> None:
        self._items = {
            APIType.OPENAI_CHAT: OpenAIChatTransformer(model_served=model_served),
            APIType.OPENAI_RESPONSES: OpenAIResponsesTransformer(model_served=model_served),
            APIType.ANTHROPIC: AnthropicTransformer(model_served=model_served),
            APIType.GOOGLE: GoogleTransformer(model_served=model_served),
        }

    def get(self, api_type: APIType):
        return self._items[api_type]


async def healthz(_: web.Request) -> web.Response:
    return web.json_response({"ok": True, "service": "BroRL ProxyServer"})


async def models(request: web.Request) -> web.Response:
    model = request.app["model_served"] or "bro-model"
    return web.json_response({"object": "list", "data": [{"id": model, "object": "model", "owned_by": "brorl"}]})


async def count_tokens(request: web.Request) -> web.Response:
    body = await request.json()
    sid = _sid_from_headers(request.headers, body)
    if sid:
        request.app["registry"].get_required(sid)
    api_type = detect_api(request.path, dict(request.headers), body)
    transformed = request.app["transforms"].get(api_type).transform_request(body)
    ids = render_chat_prompt_ids(
        request.app["tokenizer"],
        transformed.get("messages") or [],
        transformed.get("tools"),
        transformed.get("chat_template_kwargs") if isinstance(transformed.get("chat_template_kwargs"), dict) else None,
    )
    return web.json_response({"input_tokens": len(ids)})


async def count_chat_tokens(request: web.Request) -> web.Response:
    body = await request.json()
    sid = _sid_from_headers(request.headers, body)
    if sid:
        request.app["registry"].get_required(sid)
    transformed = request.app["transforms"].get(APIType.OPENAI_CHAT).transform_request(body)
    ids = render_chat_prompt_ids(
        request.app["tokenizer"],
        transformed.get("messages") or [],
        transformed.get("tools"),
        transformed.get("chat_template_kwargs") if isinstance(transformed.get("chat_template_kwargs"), dict) else None,
    )
    return web.json_response({"input_tokens": len(ids)})


def _openai_response(
    *,
    model: str,
    content: str,
    turn: Any,
    tools_schema: list[dict[str, Any]] | None,
    tool_parser: str | None,
    reasoning_parser: str | None,
) -> dict[str, Any]:
    prompt_tokens = len(turn.prompt_ids)
    completion_tokens = len(turn.output_ids)
    finish = turn.finish_reason or "stop"
    parsed = parse_model_output(
        content,
        tools_schema=tools_schema,
        tool_parser_name=tool_parser,
        reasoning_parser_name=reasoning_parser,
    )
    tool_calls = [
        {
            "id": f"call_bro_{uuid.uuid4().hex[:16]}",
            "type": "function",
            "function": {
                "name": item.get("name", "tool"),
                "arguments": json_arguments(item.get("input") or {}),
            },
        }
        for item in parsed.tool_uses
    ]
    message: dict[str, Any] = {
        "role": "assistant",
        "content": parsed.text if parsed.text else None,
    }
    if parsed.reasoning:
        message["reasoning_content"] = parsed.reasoning
    if tool_calls:
        message["tool_calls"] = tool_calls
        finish = "tool_calls"
    return {
        "id": f"chatcmpl-bro-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


async def proxy_request(request: web.Request) -> web.StreamResponse:
    body = await request.json()
    if "streamGenerateContent" in request.path:
        body["_streaming"] = True
    api_type = detect_api(request.path, dict(request.headers), body)
    transformer = request.app["transforms"].get(api_type)
    model_requested = extract_model(api_type, request.path, body, request.app["model_served"])
    model_served = request.app["model_served"]
    request_metadata = _metadata_from_request(request, body)
    sid = _sid_from_headers(request.headers, body)
    if not sid:
        raise web.HTTPUnauthorized(text="missing session api key")

    try:
        session = request.app["registry"].get_required(sid)
    except KeyError as exc:
        raise web.HTTPUnauthorized(text="unregistered session api key") from exc
    except RuntimeError as exc:
        raise web.HTTPGone(text=str(exc)) from exc

    transformed = transformer.transform_request(body)
    request_key, explicit_idempotency = _request_identity(request)
    stream = bool(body.get("stream") or transformed.get("stream") or body.get("_streaming"))
    if stream:
        raise web.HTTPBadRequest(
            text="streaming is disabled between ROLL and BroRL; terminate or synthesize streams in the ROLL transport proxy"
        )
    transformed["stream"] = False

    async with session.lock:
        cached = session.token_cache.lookup(request_key if explicit_idempotency else None)
        if cached is None:
            prompt_ids = render_chat_prompt_ids(
                request.app["tokenizer"],
                transformed.get("messages") or [],
                transformed.get("tools"),
                transformed.get("chat_template_kwargs") if isinstance(transformed.get("chat_template_kwargs"), dict) else None,
            )
            turn = await generate_turn(
                prompt_ids=prompt_ids,
                session=session,
                body=transformed,
                app=request.app,
                sid=sid,
            )
            if session.closed:
                logger.warning(
                    "[BroRL proxy] discard completion after session close sid_hash=%s rollout_id=%s",
                    sid_hash(sid),
                    session.rollout_id,
                )
                raise web.HTTPGone(text="session closed before completion could be committed")
            content = request.app["tokenizer"].decode(turn.output_ids, skip_special_tokens=False)
            openai_response = _openai_response(
                model=body.get("model") or transformed.get("model") or request.app["model_served"],
                content=content,
                turn=turn,
                tools_schema=transformed.get("tools") if isinstance(transformed.get("tools"), list) else None,
                tool_parser=request.app["tool_parser"],
                reasoning_parser=request.app["reasoning_parser"],
            )
            cached = session.token_cache.append(
                api_type=str(api_type),
                request_key=request_key,
                explicit_idempotency=explicit_idempotency,
                original_request=body,
                transformed_request=transformed,
                openai_response=openai_response,
                turn=turn,
                model_requested=model_requested,
                model_served=model_served,
                metadata={
                    "path": request.path,
                    "api_type": str(api_type),
                    "request_key": request_key,
                    "explicit_idempotency": explicit_idempotency,
                    "model_requested": model_requested,
                    "model_served": model_served,
                    **request_metadata,
                },
            )
        openai_response = cached.openai_response

    return web.json_response(transformer.transform_response(openai_response, body))


def create_proxy_app(
    *,
    tokenizer: Any,
    sglang_url: str,
    model_served: str,
    registry: SessionRegistry,
    tool_parser: str | None = None,
    reasoning_parser: str | None = None,
) -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024, handler_args={"max_field_size": 32768})
    app["tokenizer"] = tokenizer
    app["registry"] = registry
    app["transforms"] = TransformManager(model_served)
    app["model_served"] = model_served
    app["tool_parser"] = tool_parser
    app["reasoning_parser"] = reasoning_parser
    install_sglang_url(app, sglang_url)
    app.router.add_get("/healthz", healthz)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/count_tokens", count_chat_tokens)
    app.router.add_post("/v1/messages/count_tokens", count_tokens)
    app.router.add_post("/rl/complete", handle_complete)
    app.router.add_post("/rl/set_reward", handle_set_reward)
    app.router.add_post("/rl/finish", handle_finish)
    app.router.add_post("/{path:.*}", proxy_request)
    return app
