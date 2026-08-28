"""A 端 v2.4：WS 客户端，接 B 的请求打到真实 worker。

本版相对 v1 的核心改进：
  - ResponsePersistentStoreV2：acked=0 绝不因 TTL/容量驱逐
  - reserve_unacked 前置：worker 执行前预留未 ack response 容量；不够直接拒绝
  - E9 早期失败检测：拆分 connect/write/read/pool timeout，TCP keepalive 30+10*3=60s
  - Grace shutdown：WS 长断 > deadline 进入 grace，等 inflight 完成后再 sys.exit
  - stable client_id：持久化到文件，重启不变
  - 异常分类细化：worker_connect_timeout / worker_write_timeout / worker_read_timeout
    / worker_unreachable / worker_pool_timeout / a_response_cache_full /
    a_internal_error / a_request_invalid

启动：
  python -m terminal_rl.tunnel_ws.relay_a_client_v24
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import random
import signal
import socket
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
import websockets

# 【v2.4.1 修复 Issue 6】兼容直接执行与模块化执行两种启动方式
try:
    from .persistence_v2 import (
        CacheCapacityError,
        ResponsePersistentStoreV2,
        estimate_response_budget,
    )
except ImportError:
    _HERE = os.path.dirname(os.path.abspath(__file__))
    _PARENT = os.path.dirname(_HERE)
    if _PARENT not in sys.path:
        sys.path.insert(0, _PARENT)
    from tunnel_ws.persistence_v2 import (  # type: ignore
        CacheCapacityError,
        ResponsePersistentStoreV2,
        estimate_response_budget,
    )


logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("kunlun.relay_a.v24")


# =====================
# 配置
# =====================
A_DB_PATH = os.environ.get("A_DB_PATH", "/var/lib/relay_a/state.db")
A_RESPONSE_MAX = int(os.environ.get("A_RESPONSE_MAX", "5000"))
A_RESPONSE_MAX_TOTAL_BYTES = int(
    os.environ.get("A_RESPONSE_MAX_TOTAL_BYTES", str(8 * 1024 ** 3))
)
A_RESPONSE_ACKED_RETENTION_S = int(
    os.environ.get("A_RESPONSE_ACKED_RETENTION_S", "1800")
)
A_TTL_AUTO_EXTEND_FACTOR = float(
    os.environ.get("A_TTL_AUTO_EXTEND_FACTOR", "2.0")
)
A_TTL_AUTO_EXTEND_MAX_S = int(
    os.environ.get("A_TTL_AUTO_EXTEND_MAX_S", "28800")
)
A_RECONNECT_DEADLINE_S = int(os.environ.get("A_RECONNECT_DEADLINE_S", "600"))
A_GRACE_SHUTDOWN_S = int(os.environ.get("A_GRACE_SHUTDOWN_S", "7200"))
A_MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", "2048"))
A_CLIENT_ID_FILE = os.environ.get(
    "A_CLIENT_ID_FILE", "/var/lib/relay_a/client_id",
)
A_SWEEP_INTERVAL_S = int(os.environ.get("A_SWEEP_INTERVAL_S", "3600"))

# E9 timeout 分层
A_CONNECT_TIMEOUT_S = float(os.environ.get("A_CONNECT_TIMEOUT_S", "30"))
A_WRITE_TIMEOUT_S = float(os.environ.get("A_WRITE_TIMEOUT_S", "60"))
A_POOL_TIMEOUT_S = float(os.environ.get("A_POOL_TIMEOUT_S", "30"))
A_TCP_KEEPALIVE_IDLE_S = int(os.environ.get("A_TCP_KEEPALIVE_IDLE_S", "30"))
A_TCP_KEEPALIVE_INTERVAL_S = int(
    os.environ.get("A_TCP_KEEPALIVE_INTERVAL_S", "10")
)
A_TCP_KEEPALIVE_COUNT = int(os.environ.get("A_TCP_KEEPALIVE_COUNT", "3"))

# B 端连接
B_BASE = os.environ.get("B_BASE", "")
API_KEY = os.environ.get("API_KEY", "")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _jitter(base: float, ratio: float = 0.2) -> float:
    return base * (1 - ratio + random.random() * 2 * ratio)


def _compute_retention(timeout_s: float) -> int:
    """A 端 acked retention。未 ack 不生效，仅 acked 历史清理用。"""
    return min(
        A_TTL_AUTO_EXTEND_MAX_S,
        max(
            A_RESPONSE_ACKED_RETENTION_S,
            int(timeout_s * A_TTL_AUTO_EXTEND_FACTOR),
        ),
    )


def _load_or_create_client_id() -> str:
    """持久化 client_id，重启不变。"""
    p = Path(A_CLIENT_ID_FILE)
    if p.exists():
        text = p.read_text(encoding="utf-8").strip()
        if text:
            return text
    cid = "a-" + uuid.uuid4().hex[:16]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(cid, encoding="utf-8")
    return cid


def _build_keepalive_socket_options() -> list:
    """TCP keepalive socket options。Linux 专属常量做兼容。"""
    opts = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    if hasattr(socket, "TCP_KEEPIDLE"):
        opts.append(
            (socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, A_TCP_KEEPALIVE_IDLE_S)
        )
    if hasattr(socket, "TCP_KEEPINTVL"):
        opts.append(
            (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, A_TCP_KEEPALIVE_INTERVAL_S)
        )
    if hasattr(socket, "TCP_KEEPCNT"):
        opts.append(
            (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, A_TCP_KEEPALIVE_COUNT)
        )
    return opts


def _ws_connect(uri: str, headers: Dict[str, str]):
    """websockets.connect 兼容不同版本 header 参数名。"""
    try:
        return websockets.connect(
            uri, additional_headers=headers,
            ping_interval=20, ping_timeout=20, close_timeout=5,
            max_size=8 * 1024 * 1024,
        )
    except TypeError:
        return websockets.connect(
            uri, extra_headers=headers,
            ping_interval=20, ping_timeout=20, close_timeout=5,
            max_size=8 * 1024 * 1024,
        )


def _error_envelope(
    request_id: str, status: int, code: str, detail: str,
) -> Dict[str, Any]:
    """统一错误 envelope 格式。"""
    return {
        "type": "http_response",
        "id": request_id,
        "status": status,
        "headers": {},
        "body_b64": None,
        "truncated": False,
        "tunnel_error": code,
        "error_detail": detail,
    }


# =====================
# 发往 worker 的 HTTP 客户端（E9）
# =====================
class OutboundHttpWorker:
    """拆分 timeout + TCP keepalive。"""

    def __init__(self) -> None:
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "OutboundHttpWorker":
        # 自定义 transport（为了 socket keepalive + connection limit）会让 httpx
        # 完全忽略 HTTP_PROXY / HTTPS_PROXY 等代理 env。所以这里显式从 env 读
        # 代理 URL，并按 schema 注入 mounts，让 worker URL 可以经代理访问。
        # 不设代理 env 时行为完全等同改造前（直连）。
        proxy_url = (
            os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
            or os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
            or os.environ.get("ALL_PROXY") or os.environ.get("all_proxy")
        )

        limits = httpx.Limits(
            max_connections=A_MAX_CONCURRENCY,
            max_keepalive_connections=min(512, A_MAX_CONCURRENCY),
            keepalive_expiry=30.0,
        )
        sock_opts = _build_keepalive_socket_options()

        client_kwargs: Dict[str, Any] = dict(
            follow_redirects=True,
            http2=True,
        )

        if proxy_url:
            # 走代理路径：所有 http/https 流量通过 proxy_url
            # （httpx 内部仍会尊重 NO_PROXY env 自动跳过列表里的主机）
            proxy_transport = httpx.AsyncHTTPTransport(
                proxy=proxy_url,
                limits=limits,
                socket_options=sock_opts,
            )
            # 兜底（NO_PROXY 命中等场景）用直连 transport
            direct_transport = httpx.AsyncHTTPTransport(
                limits=limits,
                socket_options=sock_opts,
            )
            client_kwargs["mounts"] = {
                "http://": proxy_transport,
                "https://": proxy_transport,
                "all://": direct_transport,   # fallback
            }
            logger.info(
                "[A] OutboundHttpWorker using proxy: %s (NO_PROXY=%s)",
                proxy_url, os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "(none)",
            )
        else:
            # 直连：保持改造前行为
            client_kwargs["transport"] = httpx.AsyncHTTPTransport(
                limits=limits,
                socket_options=sock_opts,
            )
            logger.info("[A] OutboundHttpWorker direct (no proxy env detected)")

        self._client = httpx.AsyncClient(**client_kwargs)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    async def handle_request(
        self, msg: Dict[str, Any],
    ) -> Dict[str, Any]:
        """调 worker，返回 v2.4 envelope。"""
        request_id = str(msg.get("id"))
        method = (msg.get("method") or "GET").upper()
        url = msg.get("url")
        headers = msg.get("headers") or {}
        timeout_s = float(msg.get("timeout_s") or 300)
        max_body_bytes = int(msg.get("max_body_bytes") or 2 * 1024 * 1024)

        # 参数校验
        body = b""
        body_b64 = msg.get("body_b64")
        if body_b64:
            try:
                body = base64.b64decode(body_b64)
            except Exception as e:
                return _error_envelope(
                    request_id, 400, "a_request_invalid",
                    f"invalid body_b64: {e!r}",
                )
        if not url or not isinstance(url, str):
            return _error_envelope(
                request_id, 400, "a_request_invalid", "missing url",
            )

        assert self._client is not None

        # E9 拆分 timeout
        timeout_obj = httpx.Timeout(
            connect=A_CONNECT_TIMEOUT_S,
            write=A_WRITE_TIMEOUT_S,
            read=timeout_s + 10,
            pool=A_POOL_TIMEOUT_S,
        )

        start_ms = _now_ms()
        try:
            resp = await self._client.request(
                method, url, headers=headers, content=body,
                timeout=timeout_obj,
            )
        except httpx.ConnectTimeout as e:
            return _error_envelope(
                request_id, 504, "worker_connect_timeout",
                f"{type(e).__name__}: {str(e)[:200]}",
            )
        except httpx.WriteTimeout as e:
            return _error_envelope(
                request_id, 504, "worker_write_timeout",
                f"{type(e).__name__}: {str(e)[:200]}",
            )
        except httpx.PoolTimeout as e:
            return _error_envelope(
                request_id, 503, "worker_pool_timeout",
                f"{type(e).__name__}: {str(e)[:200]}",
            )
        except httpx.ReadTimeout as e:
            return _error_envelope(
                request_id, 504, "worker_read_timeout",
                f"{type(e).__name__}: {str(e)[:200]}",
            )
        except (httpx.ConnectError, httpx.NetworkError) as e:
            return _error_envelope(
                request_id, 502, "worker_unreachable",
                f"{type(e).__name__}: {str(e)[:200]}",
            )
        except httpx.RemoteProtocolError as e:
            return _error_envelope(
                request_id, 502, "worker_unreachable",
                f"{type(e).__name__}: {str(e)[:200]}",
            )
        except httpx.HTTPError as e:
            return _error_envelope(
                request_id, 502, "worker_http_error",
                f"{type(e).__name__}: {str(e)[:200]}",
            )
        except Exception as e:
            return _error_envelope(
                request_id, 599, "a_internal_error",
                f"{type(e).__name__}: {str(e)[:200]}",
            )

        content = resp.content
        truncated = False
        if len(content) > max_body_bytes:
            content = content[:max_body_bytes]
            truncated = True

        out_headers: Dict[str, str] = {}
        for k, v in resp.headers.items():
            if k.lower() in {"transfer-encoding", "content-encoding", "connection"}:
                continue
            out_headers[k] = v

        cost_ms = _now_ms() - start_ms
        logger.info(
            "[A] worker done id=%s status=%d body_size=%d cost_ms=%d",
            request_id, resp.status_code, len(content), cost_ms,
        )
        return {
            "type": "http_response",
            "id": request_id,
            "status": resp.status_code,
            "headers": out_headers,
            "body_b64": base64.b64encode(content).decode("ascii"),
            "truncated": truncated,
            "tunnel_error": None,
            "error_detail": None,
        }


# =====================
# 持久化 cache 层（v2.4）
# =====================
class PersistentResponseCacheV2:
    """封装 ResponsePersistentStoreV2，提供幂等的 ensure_response_task 接口。"""

    def __init__(self, store: ResponsePersistentStoreV2) -> None:
        self._store = store
        self._lock = asyncio.Lock()
        self._inflight: Dict[str, asyncio.Task] = {}

    async def ack(self, request_id: str) -> None:
        await self._store.ack_delete(request_id)
        async with self._lock:
            t = self._inflight.pop(request_id, None)
        if t is not None and not t.done():
            t.cancel()

    async def get_cached(
        self, request_id: str,
    ) -> Optional[Dict[str, Any]]:
        return await self._store.get(request_id)

    async def ensure_response_task(
        self,
        request_id: str,
        create_coro,
        *,
        retention_s: int,
        response_budget_bytes: int,
    ) -> asyncio.Task:
        """v2.4 核心接口：reserve 前置 + worker 执行 + put。

        返回的 task 会 resolve 成一个 envelope（可能是真实 response，也可能是
        tunnel_error="a_response_cache_full" 或 "a_internal_error"）。
        """
        # 命中 committed cache 直接复用
        cached = await self._store.get(request_id)
        if cached is not None:
            async def _done():
                return cached
            return asyncio.create_task(_done())

        async with self._lock:
            existing = self._inflight.get(request_id)
            if existing is not None:
                return existing

            # 【V2 关键】worker 执行前先 reserve 容量
            try:
                await self._store.reserve_unacked(
                    request_id, response_budget_bytes,
                )
            except CacheCapacityError as e:
                # 直接构造 envelope，**不执行 worker**
                err_env = _error_envelope(
                    request_id, 503, "a_response_cache_full", str(e),
                )

                async def _done_err():
                    return err_env
                return asyncio.create_task(_done_err())

            async def _run_once():
                try:
                    resp = await create_coro()
                except asyncio.CancelledError:
                    # 取消时释放 reservation
                    await self._store.release_reservation(request_id)
                    raise
                except Exception as e:
                    # 【R1 修正】兜底异常输出新 envelope 格式
                    resp = _error_envelope(
                        request_id, 599, "a_internal_error",
                        f"{type(e).__name__}: {str(e)[:200]}",
                    )
                # v2.4.3: A 端 transient 错误不写持久化 cache。否则 client 用
                # 同 idem_key retry 时 A.ensure_response_task cache hit 直接返回
                # 旧的 5xx，httpx 永远不会被再调一次，retry 预算白白耗光。
                # 跟 B 端 v2.4.2 / v2.4.4 对称。worker 端 exec_tool_singleflight
                # 按 (lease_id, idem_key) 兜底防止重复执行；跳过缓存安全。
                #
                # v2.4.4 扩展：同时把"真 worker 5xx"也排除在缓存外。原因——上游
                # 反向代理（worker 机器前的 nginx / LB）偶尔会返 502/503/504 with
                # body=空，httpx 走的是成功路径，envelope.tunnel_error=None，
                # 但 envelope.status=5xx。这种 transient 5xx 没理由被 cache
                # 30 分钟，否则 retry 全部 cache-hit 锁死同一 5xx。
                _resp_status = resp.get("status")
                _is_transient_5xx = (
                    isinstance(_resp_status, int) and _resp_status >= 500
                )
                if resp.get("tunnel_error") or _is_transient_5xx:
                    logger.warning(
                        "[A] skip cache for transient response id=%s "
                        "tunnel_error=%s status=%s detail=%s",
                        request_id, resp.get("tunnel_error"),
                        _resp_status,
                        str(resp.get("error_detail") or "")[:200],
                    )
                    try:
                        await self._store.release_reservation(request_id)
                    except Exception:
                        pass
                    async with self._lock:
                        self._inflight.pop(request_id, None)
                    return resp

                # 【v2.4.1 修复 Issue 3】fail-closed: put_unacked 失败时不能继续
                # 把 resp 当成成功响应发回 B；否则 B 会 ack A，但 A 本地无 durable 副本，
                # 破坏"completed-state at-most-once"承诺。
                #
                # 修复方式：put 失败时把 resp 替换成 a_persistence_failure envelope，
                # 同时 release reservation。B 看到 tunnel_error 后不会写 cache，env_client
                # 看到后抛 TunnelError，由上游决定重试（worker 端如有 idempotency 兜底）。
                try:
                    await self._store.put_unacked(
                        request_id, resp, retention_s=retention_s,
                    )
                except Exception as e:
                    logger.exception(
                        "[A] put_unacked FAILED id=%s, fail-closed: %r",
                        request_id, e,
                    )
                    # 显式释放 reservation 防止占用容量
                    try:
                        await self._store.release_reservation(request_id)
                    except Exception:
                        pass
                    # 替换为持久化失败的 envelope（fail-closed）
                    resp = _error_envelope(
                        request_id, 599, "a_persistence_failure",
                        f"put_unacked failed: {type(e).__name__}: {str(e)[:200]}",
                    )
                async with self._lock:
                    self._inflight.pop(request_id, None)
                return resp

            task = asyncio.create_task(_run_once())
            self._inflight[request_id] = task
            return task

    async def resend_all(self, ws, send_lock: asyncio.Lock) -> None:
        """重连后补发所有未 ack response 给 B。"""
        unacked = await self._store.list_unacked()
        if unacked:
            logger.info("[A] Resend cached responses: %d", len(unacked))
        for _, payload in unacked.items():
            try:
                async with send_lock:
                    await ws.send(json.dumps(payload, ensure_ascii=False))
            except Exception:
                return

    def inflight_count(self) -> int:
        return len(self._inflight)


# =====================
# 主循环
# =====================
async def _handle_one(
    ws,
    worker: OutboundHttpWorker,
    req: Dict[str, Any],
    semaphore: asyncio.Semaphore,
    send_lock: asyncio.Lock,
    cache: PersistentResponseCacheV2,
) -> None:
    """处理一个从 B 收到的 http_request。"""
    request_id = str(req.get("id", ""))
    if not request_id:
        return

    timeout_s = float(req.get("timeout_s", 300))
    max_body_bytes = int(req.get("max_body_bytes") or 2 * 1024 * 1024)
    retention_s = _compute_retention(timeout_s)
    budget_bytes = estimate_response_budget(max_body_bytes)

    async def _do_request():
        async with semaphore:
            return await worker.handle_request(req)

    try:
        task = await cache.ensure_response_task(
            request_id, _do_request,
            retention_s=retention_s,
            response_budget_bytes=budget_bytes,
        )
    except Exception as e:
        # ensure_response_task 内部应该自己兜底，这里防御性处理
        logger.exception(
            "[A] ensure_response_task failed id=%s: %r", request_id, e,
        )
        resp = _error_envelope(
            request_id, 599, "a_internal_error",
            f"ensure_response_task: {type(e).__name__}: {str(e)[:200]}",
        )
    else:
        try:
            resp = await task
        except Exception as e:
            resp = _error_envelope(
                request_id, 599, "a_internal_error",
                f"task failed: {type(e).__name__}: {str(e)[:200]}",
            )

    # 发送 envelope 回 B
    try:
        async with send_lock:
            await ws.send(json.dumps(resp, ensure_ascii=False))
    except Exception as e:
        logger.warning(
            "[A] send_to_b failed id=%s: %r (kept in unacked store)",
            request_id, e,
        )


async def _periodic_orphan_sweep(store: ResponsePersistentStoreV2) -> None:
    while True:
        await asyncio.sleep(A_SWEEP_INTERVAL_S)
        try:
            n = await store.sweep_orphans()
            if n > 0:
                logger.warning(
                    "[A] swept %d orphan reservations", n,
                )
        except Exception as e:
            logger.exception("[A] orphan sweep failed: %r", e)


async def run_forever() -> None:
    if not B_BASE:
        raise SystemExit("Missing env var: B_BASE.")

    client_id = _load_or_create_client_id()
    logger.info("[A] client_id=%s", client_id)

    sep = "&" if "?" in B_BASE else "?"
    uri = f"{B_BASE.rstrip('/')}/ws{sep}client_id={client_id}"
    # B 端 relay_b_server_v24.py 不做鉴权（鉴权由 B 上游网关完成）。
    # 只有当 API_KEY 显式设置时才带 Authorization 头，便于穿透额外的网关 / 代理。
    headers = {"X-Client-Id": client_id}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"

    semaphore = asyncio.Semaphore(A_MAX_CONCURRENCY)
    stop_event = asyncio.Event()

    def _stop(*_args):
        stop_event.set()

    try:
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGINT, _stop)
        loop.add_signal_handler(signal.SIGTERM, _stop)
    except NotImplementedError:
        pass

    store = ResponsePersistentStoreV2(
        A_DB_PATH,
        max_items=A_RESPONSE_MAX,
        max_total_bytes=A_RESPONSE_MAX_TOTAL_BYTES,
        acked_retention_s=A_RESPONSE_ACKED_RETENTION_S,
    )
    cache = PersistentResponseCacheV2(store)

    # orphan sweep 后台任务
    asyncio.create_task(_periodic_orphan_sweep(store))

    backoff = 1.0
    first_disconnect_at: Optional[float] = None
    grace_started_at: Optional[float] = None

    async with OutboundHttpWorker() as worker:
        while not stop_event.is_set():
            try:
                async with _ws_connect(uri, headers) as ws:
                    logger.info("[A] WS connected: %s", uri)
                    backoff = 1.0
                    first_disconnect_at = None
                    grace_started_at = None

                    send_lock = asyncio.Lock()
                    await cache.resend_all(ws, send_lock)

                    async for text in ws:
                        try:
                            data = json.loads(text)
                        except json.JSONDecodeError:
                            continue

                        t = data.get("type")
                        request_id = data.get("id")

                        if t == "http_ack":
                            if request_id:
                                await cache.ack(str(request_id))
                            continue

                        if t == "http_request":
                            asyncio.create_task(_handle_one(
                                ws, worker, data, semaphore, send_lock, cache,
                            ))

            except Exception as e:
                now = time.time()
                if first_disconnect_at is None:
                    first_disconnect_at = now
                offline = now - first_disconnect_at
                inflight_n = cache.inflight_count()

                # 检查是否进入 grace shutdown
                if offline > A_RECONNECT_DEADLINE_S:
                    if grace_started_at is None:
                        grace_started_at = now
                        logger.error(
                            "[A] WS offline %.0fs reached deadline %ds. "
                            "Grace shutdown begins. inflight=%d, max wait %ds.",
                            offline, A_RECONNECT_DEADLINE_S,
                            inflight_n, A_GRACE_SHUTDOWN_S,
                        )

                    if inflight_n == 0:
                        logger.error(
                            "[A] FATAL: WS offline %.0fs, no inflight, exiting.",
                            offline,
                        )
                        store.close()
                        sys.exit(1)

                    grace_elapsed = now - grace_started_at
                    if grace_elapsed > A_GRACE_SHUTDOWN_S:
                        logger.error(
                            "[A] FATAL: grace shutdown %.0fs exceeded. "
                            "Abandoning %d inflight tasks.",
                            grace_elapsed, inflight_n,
                        )
                        store.close()
                        sys.exit(1)

                    logger.warning(
                        "[A] WS offline %.0fs, grace %.0fs/%ds, inflight=%d",
                        offline, grace_elapsed, A_GRACE_SHUTDOWN_S, inflight_n,
                    )

                sleep_s = min(30.0, _jitter(backoff))
                logger.info(
                    "[A] WS disconnected (%r); offline=%.0fs reconnect in %.1fs",
                    e, offline, sleep_s,
                )
                await asyncio.sleep(sleep_s)
                backoff = min(30.0, backoff * 2)

    store.close()


if __name__ == "__main__":
    asyncio.run(run_forever())
