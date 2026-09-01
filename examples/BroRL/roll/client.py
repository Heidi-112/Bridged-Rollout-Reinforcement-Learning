from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import aiohttp
import httpx

from .pool import RollEndpoint
from .tunnel_client import TunnelError
from .tunnel_client import WorkerUnreachableError
from .tunnel_client import classify_response
from .tunnel_client import post_raw


logger = logging.getLogger(__name__)

_RETRYABLE_TUNNEL_CODES = {"tunnel:no_ws", "tunnel:b_wait_timeout", "tunnel:overload"}

# ROLL /rollout/start replies 429 {"error": "capacity_full", "retry_after": N}
# while at ROLL_MAX_CONCURRENT capacity. That is a queue-wait signal, not a
# failure: nothing was created server side and the start idempotency key is
# stable, so re-sending is safe.
_CAPACITY_RETRY_MIN_S = 1.0
_CAPACITY_RETRY_MAX_S = 30.0
_CAPACITY_RETRY_DEFAULT_S = 5.0


def _is_capacity_full_error(exc: BaseException) -> bool:
    return isinstance(exc, WorkerStatusError) and exc.status == 429


def _capacity_retry_after_s(exc: WorkerStatusError) -> float:
    delay = _CAPACITY_RETRY_DEFAULT_S
    if isinstance(exc.body, dict):
        try:
            delay = float(exc.body.get("retry_after", _CAPACITY_RETRY_DEFAULT_S))
        except (TypeError, ValueError):
            delay = _CAPACITY_RETRY_DEFAULT_S
    return min(_CAPACITY_RETRY_MAX_S, max(_CAPACITY_RETRY_MIN_S, delay))


@dataclass(frozen=True)
class ContractUrls:
    proxy_root_url: str
    control_base_url: str
    inference_base_urls: dict[str, str]
    relay_session_id: str | None = None
    callback_relay_base_url: str | None = None


@dataclass(frozen=True)
class RolloutHandle:
    rollout_id: str
    addr: str
    status_url: str
    cancel_url: str


def _relay_session_id(rollout_id: str) -> str:
    return hashlib.sha1(rollout_id.encode("utf-8")).hexdigest()[:24]


def _json_body_b64(payload: Any) -> str | None:
    if payload is None:
        return None
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


def _decode_body(body_b64: Any) -> Any:
    if not body_b64:
        return None
    raw = base64.b64decode(str(body_b64))
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw.decode("utf-8", errors="replace")


def _fetch_payload(
    *,
    method: str,
    url: str,
    idem: str,
    body: Any = None,
    headers: dict[str, str] | None = None,
    timeout_s: float = 30.0,
    max_body_bytes: int | None = None,
) -> dict[str, Any]:
    payload = {
        "method": method,
        "url": url,
        "headers": dict(headers or {}),
        "body_b64": _json_body_b64(body),
        "client_request_id": idem,
        "timeout_s": timeout_s,
    }
    if max_body_bytes is not None:
        payload["max_body_bytes"] = int(max_body_bytes)
    return payload


class WorkerStatusError(RuntimeError):
    def __init__(self, status: int, body: Any) -> None:
        super().__init__(f"ROLL worker failed {status}: {body}")
        self.status = status
        self.body = body


class RolloutAbortedByTrainer(RuntimeError):
    """Slime's dynamic-sampling abort fired while this rollout was still
    queued (429 capacity wait) or waiting for its remote result. The caller
    maps this to an abort_sample; no server-side work needs cancelling unless
    the raiser already cancelled it."""

    def __init__(self, rollout_id: str) -> None:
        super().__init__(f"rollout {rollout_id} aborted by trainer (dynamic sampling)")
        self.rollout_id = rollout_id


def _unwrap_fetch_envelope(envelope: Any) -> Any:
    if not isinstance(envelope, dict):
        return envelope
    if envelope.get("tunnel_error"):
        code = str(envelope.get("tunnel_error") or "tunnel:unknown")
        detail = str(envelope.get("error_detail") or "")
        status = int(envelope.get("status") or 503)
        if code.startswith("worker_"):
            raise WorkerUnreachableError(code, detail, status=status)
        raise TunnelError(code, detail, status=status)
    if envelope.get("truncated"):
        raise RuntimeError("tunnel response body was truncated")
    status = envelope.get("status")
    body = _decode_body(envelope.get("body_b64"))
    if isinstance(status, int) and status >= 400:
        raise WorkerStatusError(status, body)
    return body


async def _interruptible_sleep(delay: float, rollout_id: str, abort_check: Callable[[], bool] | None) -> None:
    if abort_check is None:
        await asyncio.sleep(delay)
        return
    end = time.monotonic() + delay
    while True:
        if abort_check():
            raise RolloutAbortedByTrainer(rollout_id)
        remaining = end - time.monotonic()
        if remaining <= 0:
            return
        await asyncio.sleep(min(1.0, remaining))


def _is_retryable_control_error(exc: BaseException) -> bool:
    if isinstance(exc, WorkerUnreachableError):
        return True
    if isinstance(exc, TunnelError):
        return exc.code in _RETRYABLE_TUNNEL_CODES
    if isinstance(exc, WorkerStatusError):
        return exc.status >= 500
    return isinstance(exc, (httpx.NetworkError, httpx.TimeoutException, aiohttp.ClientError, asyncio.TimeoutError))


class RollClient:
    def __init__(self, cfg, *, proxy_root_url: str) -> None:
        self.cfg = cfg
        self.proxy_root_url = proxy_root_url.rstrip("/")

    def make_handle(self, endpoint: RollEndpoint, rollout_id: str) -> RolloutHandle:
        base = endpoint.base_url.rstrip("/")
        return RolloutHandle(
            rollout_id=rollout_id,
            addr=base,
            status_url=f"{base}/rollout/{rollout_id}/status",
            cancel_url=f"{base}/rollout/{rollout_id}/cancel",
        )

    async def prepare_callback_route(self, sid: str, rollout_id: str, api_key: str, *, ttl_s: float | None = None) -> ContractUrls:
        root = self.proxy_root_url
        if self.cfg.roll_agent_access_mode != "relay_proxy":
            return ContractUrls(root, root, {"openai": f"{root}/v1", "anthropic": root, "google": root})

        relay_root = self.cfg.callback_relay_base_url.rstrip("/")
        if not relay_root:
            if not self.cfg.relay_loopback_ok:
                raise RuntimeError("relay callback base url is required; set BRO_RELAY_LOOPBACK_OK=1 only for lab loopback")
            # Relay mode can still be used for BRO->ROLL only in simple lab tests.
            return ContractUrls(root, root, {"openai": f"{root}/v1", "anthropic": root, "google": root})

        session_id = _relay_session_id(rollout_id)
        if self.cfg.callback_relay_register_url:
            # Sync from forward_request remediation: B relay must receive the
            # complete BroRL session key and BroRL base URL. The ROLL local proxy,
            # not this contract URL, owns agent-facing inference routing in relay mode.
            payload = {
                "relay_session_id": session_id,
                "bro_base_url": self.proxy_root_url,
                "session_api_key": api_key,
                "ttl_seconds": float(ttl_s if ttl_s is not None else self.cfg.callback_relay_ttl_s),
            }
            await self._post_callback_relay(
                self.cfg.callback_relay_register_url,
                payload,
                idem=f"{rollout_id}:callback-register",
                timeout_s=10.0,
                max_retries=self.cfg.callback_register_max_retries,
            )
        return ContractUrls(
            root,
            root,
            {"openai": f"{root}/v1", "anthropic": root, "google": root},
            relay_session_id=session_id,
            callback_relay_base_url=relay_root,
        )

    async def deregister_callback(self, rollout_id: str) -> None:
        if self.cfg.roll_agent_access_mode != "relay_proxy":
            return
        close_url = self.cfg.callback_relay_close_url or _derive_close_url(self.cfg.callback_relay_register_url)
        if not close_url:
            return
        # Sync from forward_request remediation: close is TTL based. It blocks new
        # inference forwarding while preserving the /rl/complete acknowledgement window.
        payload = {
            "relay_session_id": _relay_session_id(rollout_id),
            "complete_ack_ttl_seconds": self.cfg.callback_relay_complete_ttl_s,
        }
        await self._post_callback_relay(
            close_url,
            payload,
            idem=f"{rollout_id}:callback-close",
            timeout_s=5.0,
            max_retries=self.cfg.callback_close_max_retries,
            raise_on_status=False,
        )

    async def start_rollout(
        self,
        handle: RolloutHandle,
        contract: dict[str, Any],
        *,
        wait_deadline_mono: float | None = None,
        abort_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Start a rollout, waiting out ROLL 429 capacity_full backpressure.

        ``wait_deadline_mono`` is a ``time.monotonic()`` timestamp: while the
        server keeps answering 429 the start is re-sent until dispatching would
        leave no useful rollout budget, at which point the last 429 is raised
        to the caller. The worker-level Idempotency-Key stays stable across
        retries; in relay mode the relay-level request id varies per retry so
        the B-relay 4xx completion cache cannot replay the first 429.

        ``abort_check`` (dynamic sampling): polled between capacity retries in
        <=1s slices so a queued surplus rollout exits within about a second of
        slime's abort instead of sleeping out a full retry_after window. Raises
        ``RolloutAbortedByTrainer``; nothing was created server side.
        """
        url = f"{handle.addr}/rollout/start"
        idem = f"{handle.rollout_id}:start"
        capacity_retries = 0
        while True:
            if abort_check is not None and abort_check():
                raise RolloutAbortedByTrainer(handle.rollout_id)
            try:
                relay_request_id = idem if capacity_retries == 0 else f"{idem}:cap{capacity_retries}"
                return await self._post_control(url, contract, idem=idem, relay_request_id=relay_request_id)
            except WorkerStatusError as exc:
                if not _is_capacity_full_error(exc):
                    raise
                delay = _capacity_retry_after_s(exc)
                now = time.monotonic()
                if wait_deadline_mono is None or now + delay > wait_deadline_mono:
                    raise
                capacity_retries += 1
                logger.warning(
                    "[BroRL] ROLL capacity full for rollout_id=%s addr=%s; retry %d in %.1fs (wait budget left %.0fs)",
                    handle.rollout_id,
                    handle.addr,
                    capacity_retries,
                    delay,
                    wait_deadline_mono - now,
                )
                await _interruptible_sleep(delay, handle.rollout_id, abort_check)

    async def cancel(self, handle: RolloutHandle) -> None:
        await self._post_control(handle.cancel_url, {"rollout_id": handle.rollout_id}, idem=f"{handle.rollout_id}:cancel")

    async def status(self, handle: RolloutHandle) -> dict[str, Any]:
        idem = f"{handle.rollout_id}:status"
        if self.cfg.connectivity_mode == "relay":
            payload = _fetch_payload(
                method="GET",
                url=handle.status_url,
                idem=idem,
                headers=self._worker_headers(idem),
                timeout_s=self.cfg.fetch_transport_timeout_s,
                max_body_bytes=self.cfg.tunnel_fetch_max_body_bytes,
            )
            return await self._fetch_with_retry(payload, idem=idem)
        return await self._get_control(handle.status_url, idem=idem)

    async def _post_control(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        idem: str,
        relay_request_id: str | None = None,
    ) -> dict[str, Any]:
        # ``idem`` is the worker-level Idempotency-Key and must stay stable
        # across retries so the ROLL server deduplicates task creation.
        # ``relay_request_id`` (relay mode only) is the B-relay completion-cache
        # key: capacity retries must vary it, because the relay caches 4xx
        # bodies (including 429 capacity_full) as deterministic failures and a
        # reused id would keep replaying the cached 429 instead of re-asking
        # the worker.
        if self.cfg.connectivity_mode == "relay":
            rid = relay_request_id or idem
            envelope = _fetch_payload(
                method="POST",
                url=url,
                idem=rid,
                body=payload,
                headers=self._worker_headers(idem),
                timeout_s=self.cfg.fetch_transport_timeout_s,
                max_body_bytes=self.cfg.tunnel_fetch_max_body_bytes,
            )
            return await self._fetch_with_retry(envelope, idem=rid)
        timeout = aiohttp.ClientTimeout(total=self.cfg.fetch_transport_timeout_s)
        attempts = max(1, int(self.cfg.tunnel_fetch_max_retries))
        last_exc: BaseException | None = None
        for attempt in range(1, attempts + 1):
            try:
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.post(url, json=payload, headers=self._worker_headers(idem)) as resp:
                        data = await resp.json(content_type=None)
                        if resp.status >= 400:
                            raise WorkerStatusError(resp.status, data)
                        return data
            except WorkerStatusError as exc:
                last_exc = exc
                if attempt >= attempts or not _is_retryable_control_error(exc):
                    raise
                await asyncio.sleep(self._retry_delay(attempt))
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                last_exc = exc
                if attempt >= attempts:
                    raise
                await asyncio.sleep(self._retry_delay(attempt))
        assert last_exc is not None
        raise last_exc

    async def _get_control(self, url: str, *, idem: str) -> dict[str, Any]:
        timeout = aiohttp.ClientTimeout(total=self.cfg.fetch_transport_timeout_s)
        attempts = max(1, int(self.cfg.tunnel_fetch_max_retries))
        last_exc: BaseException | None = None
        for attempt in range(1, attempts + 1):
            try:
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.get(url, headers=self._worker_headers(idem)) as resp:
                        data = await resp.json(content_type=None)
                        if resp.status >= 400:
                            raise WorkerStatusError(resp.status, data)
                        return data
            except WorkerStatusError as exc:
                last_exc = exc
                if attempt >= attempts or not _is_retryable_control_error(exc):
                    raise
                await asyncio.sleep(self._retry_delay(attempt))
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                last_exc = exc
                if attempt >= attempts:
                    raise
                await asyncio.sleep(self._retry_delay(attempt))
        assert last_exc is not None
        raise last_exc

    def _worker_headers(self, idem: str) -> dict[str, str]:
        headers = {"Idempotency-Key": idem}
        if self.cfg.roll_control_auth:
            headers["Authorization"] = f"Bearer {self.cfg.roll_control_auth}"
        return headers

    def _relay_headers(self, idem: str) -> dict[str, str]:
        headers = {"Idempotency-Key": idem}
        if self.cfg.tunnel_relay_auth:
            headers["Authorization"] = f"Bearer {self.cfg.tunnel_relay_auth}"
        return headers

    async def _fetch_with_retry(self, envelope: dict[str, Any], *, idem: str) -> dict[str, Any]:
        last_exc: BaseException | None = None
        attempts = max(1, int(self.cfg.tunnel_fetch_max_retries))
        for attempt in range(1, attempts + 1):
            try:
                status, headers, body = await post_raw(
                    f"{self.cfg.tunnel_b_fetch_url}/fetch",
                    envelope,
                    headers=self._relay_headers(idem),
                    max_retries=1,
                )
                return _unwrap_fetch_envelope(classify_response(status, headers, body))
            except BaseException as exc:
                last_exc = exc
                if attempt >= attempts or not _is_retryable_control_error(exc):
                    raise
                await asyncio.sleep(self._retry_delay(attempt))
        assert last_exc is not None
        raise last_exc

    async def _post_callback_relay(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        idem: str,
        timeout_s: float,
        max_retries: int,
        raise_on_status: bool = True,
    ) -> None:
        headers = {"Idempotency-Key": idem}
        if self.cfg.callback_relay_auth:
            headers["Authorization"] = f"Bearer {self.cfg.callback_relay_auth}"
        last_exc: BaseException | None = None
        attempts = max(1, int(max_retries))
        for attempt in range(1, attempts + 1):
            try:
                timeout = aiohttp.ClientTimeout(total=timeout_s)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.post(url, json=payload, headers=headers) as resp:
                        text = await resp.text()
                        if resp.status >= 500 and attempt < attempts:
                            await asyncio.sleep(self._retry_delay(attempt, base=self.cfg.callback_register_retry_base_s))
                            continue
                        if raise_on_status and resp.status >= 400:
                            raise RuntimeError(f"callback relay request failed {resp.status}: {text[:300]}")
                        return
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                last_exc = exc
                if attempt >= attempts:
                    raise
                await asyncio.sleep(self._retry_delay(attempt, base=self.cfg.callback_register_retry_base_s))
        if last_exc is not None:
            raise last_exc

    def _retry_delay(self, attempt: int, *, base: float | None = None) -> float:
        base_s = self.cfg.tunnel_fetch_retry_base_s if base is None else base
        delay = min(self.cfg.tunnel_fetch_retry_max_s, base_s * (2 ** max(0, attempt - 1)))
        if delay <= 0:
            return 0.0
        return delay + random.uniform(0.0, min(delay * 0.2, 0.5))


def build_contract(
    *,
    sid: str,
    rollout_id: str,
    task_id: str,
    timeout_s: float,
    urls: ContractUrls,
    rollout_params: dict[str, Any],
    agent_access_mode: str | None = None,
    timeout_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # Sync from BroRL direct/relay dual-branch design: keep the old relay
    # contract intact while allowing direct clusters to still route agent LLM
    # traffic through the ROLL local proxy.
    mode = agent_access_mode or ("relay_proxy" if urls.relay_session_id else "direct_bypass")
    if mode not in {"relay_proxy", "direct_proxy", "direct_bypass"}:
        raise ValueError("agent_access_mode must be relay_proxy, direct_proxy, or direct_bypass")
    proxy_required = mode in {"relay_proxy", "direct_proxy"}
    backend_mode = "relay" if mode == "relay_proxy" else "direct"
    return {
        "idempotency_key": rollout_id,
        "rollout_id": rollout_id,
        "task_id": task_id,
        "timeout_s": max(1.0, float(timeout_s)),
        "timeout_policy": dict(timeout_policy or {}),
        "proxy_root_url": urls.proxy_root_url,
        "control_base_url": urls.control_base_url,
        "inference_base_urls": urls.inference_base_urls,
        "gateway_url": urls.inference_base_urls.get("openai", urls.proxy_root_url),
        "relay_session_id": urls.relay_session_id,
        "callback_relay_base_url": urls.callback_relay_base_url,
        "roll_proxy_required": proxy_required,
        "agent_access_mode": mode,
        "roll_proxy_backend": {
            "mode": backend_mode,
            "bro_base_url": urls.proxy_root_url,
            "session_api_key": sid,
            "relay_session_id": urls.relay_session_id,
        },
        "session_api_key": sid,
        "rollout_params": rollout_params,
    }


def _derive_close_url(register_url: str) -> str:
    url = (register_url or "").rstrip("/")
    if url.endswith("/register"):
        return f"{url[: -len('/register')]}/close"
    return ""
