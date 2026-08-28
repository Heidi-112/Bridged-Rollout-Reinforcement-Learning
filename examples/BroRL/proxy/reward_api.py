from __future__ import annotations

from typing import Any

from aiohttp import web

from .routes import SessionRegistry


def _sid_from_request(request: web.Request, body: dict[str, Any]) -> str:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    if request.headers.get("X-Api-Key"):
        return request.headers["X-Api-Key"].strip()
    return str(body.get("session_id") or body.get("interaction_id") or "")


async def _complete(request: web.Request, body: dict[str, Any]) -> web.Response:
    registry: SessionRegistry = request.app["registry"]
    sid = _sid_from_request(request, body)
    if not sid:
        raise web.HTTPUnauthorized(text="missing session api key")

    rollout_id = str(body.get("rollout_id") or "")
    if not rollout_id:
        raise web.HTTPBadRequest(text="missing rollout_id")
    expected_key = f"{rollout_id}:complete"
    idem_key = request.headers.get("Idempotency-Key") or body.get("idempotency_key")
    if not idem_key:
        raise web.HTTPBadRequest(text="missing Idempotency-Key")
    if idem_key != expected_key:
        raise web.HTTPConflict(text="Idempotency-Key must be '<rollout_id>:complete'")
    ack_key = str(idem_key)
    try:
        cached = registry.ack_lookup(ack_key, sid=sid, rollout_id=rollout_id)
    except ValueError as exc:
        raise web.HTTPConflict(text=str(exc)) from exc
    if cached is not None:
        return web.json_response(cached)

    try:
        response = registry.complete_with_ack(
            sid,
            rollout_id=rollout_id,
            ack_key=ack_key,
            status=str(body.get("status") or "completed"),
            reward=body.get("reward"),
            error_kind=body.get("error_kind"),
            cleanup_ok=body.get("cleanup_ok"),
            metrics=body.get("metrics") if isinstance(body.get("metrics"), dict) else {},
        )
    except KeyError as exc:
        raise web.HTTPGone(text="session is not active and complete ack is unavailable") from exc
    except RuntimeError as exc:
        raise web.HTTPGone(text=str(exc)) from exc
    except ValueError as exc:
        raise web.HTTPConflict(text=str(exc)) from exc
    return web.json_response(response)


async def handle_complete(request: web.Request) -> web.Response:
    return await _complete(request, await request.json())


async def handle_set_reward(request: web.Request) -> web.Response:
    body = await request.json()
    sid = _sid_from_request(request, body)
    if not sid:
        raise web.HTTPUnauthorized(text="missing session api key")
    state = request.app["registry"].get_required(sid)
    state.reward = body.get("reward")
    return web.json_response({"ok": True})


async def handle_finish(request: web.Request) -> web.Response:
    body = await request.json()
    sid = _sid_from_request(request, body)
    state = request.app["registry"].get_required(sid)
    rollout_id = str(body.get("rollout_id") or state.rollout_id)
    compat = {
        "rollout_id": rollout_id,
        "status": body.get("status") or "completed",
        "reward": state.reward if body.get("reward") is None else body.get("reward"),
        "error_kind": body.get("error_kind"),
        "idempotency_key": body.get("idempotency_key") or request.headers.get("Idempotency-Key") or f"{rollout_id}:complete",
        "metrics": body.get("metrics") if isinstance(body.get("metrics"), dict) else {},
    }
    return await _complete(request, compat)
