from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from typing import Any

from aiohttp import web

from .app import create_proxy_app
from .routes import SessionRegistry, SessionResult


class _ThreadedAiohttpServer:
    def __init__(self, app: web.Application, *, host: str, port: int) -> None:
        self.app = app
        self.host = host
        self.port = int(port)
        self.loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="brorl-proxy", daemon=True)
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._exc: BaseException | None = None
        self._thread.start()
        self._ready.wait(timeout=30)
        if self._exc is not None:
            raise RuntimeError("failed to start BroRL ProxyServer") from self._exc

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._start())
            self._ready.set()
            self.loop.run_forever()
        except BaseException as exc:
            self._exc = exc
            self._ready.set()
        finally:
            self.loop.run_until_complete(self._cleanup())
            self.loop.close()

    async def _start(self) -> None:
        self._runner = web.AppRunner(self.app, handler_cancellation=True)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self.host, self.port)
        await self._site.start()
        server = getattr(self._site, "_server", None)
        sockets = getattr(server, "sockets", None) if server is not None else None
        if sockets:
            self.port = int(sockets[0].getsockname()[1])

    async def _cleanup(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    def submit(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=5)


async def _await_thread_future(fut: concurrent.futures.Future):
    return await asyncio.wrap_future(fut)


class BroProxyServer:
    """Threaded ProxyServer facade used by slime ``generate``.

    All aiohttp locks/events live on the proxy loop. Public methods are async
    wrappers so generate never touches proxy-loop-owned state directly.
    """

    def __init__(self, *, cfg: Any, tokenizer: Any) -> None:
        self.cfg = cfg
        self.registry = SessionRegistry(complete_ack_ttl_s=cfg.callback_relay_complete_ttl_s)
        app = create_proxy_app(
            tokenizer=tokenizer,
            sglang_url=cfg.sglang_url,
            model_served=cfg.model_served,
            registry=self.registry,
            tool_parser=cfg.tool_parser,
            reasoning_parser=cfg.reasoning_parser,
        )
        self._server = _ThreadedAiohttpServer(app, host=cfg.proxy_host, port=cfg.proxy_port)
        self.root_url = cfg.direct_proxy_root(self._server.port)

    async def register_route(
        self,
        sid: str,
        rollout_id: str,
        *,
        sampling_defaults: dict[str, Any],
        max_context_tokens: int,
        ttl_s: float,
    ) -> None:
        async def _inner() -> None:
            self.registry.register(
                sid,
                rollout_id,
                sampling_defaults=sampling_defaults,
                max_context_tokens=max_context_tokens,
                ttl_s=ttl_s,
            )

        await _await_thread_future(self._server.submit(_inner()))

    async def wait_for_finish(self, sid: str, *, timeout_s: float | None) -> SessionResult:
        async def _inner() -> SessionResult:
            return await self.registry.wait(sid, timeout_s)

        return await _await_thread_future(self._server.submit(_inner()))

    async def mark_complete_from_status(
        self,
        sid: str,
        *,
        rollout_id: str,
        status: str,
        reward: float | dict[str, Any] | None,
        error_kind: str | None = None,
        cleanup_ok: bool | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> SessionResult:
        async def _inner() -> SessionResult:
            return self.registry.mark_complete(
                sid,
                rollout_id=rollout_id,
                status=status,
                reward=reward,
                error_kind=error_kind,
                cleanup_ok=cleanup_ok,
                metrics=metrics,
            )

        return await _await_thread_future(self._server.submit(_inner()))

    async def finish_route(self, sid: str):
        async def _inner():
            return self.registry.pop(sid)

        return await _await_thread_future(self._server.submit(_inner()))

    def stop(self) -> None:
        self._server.stop()
