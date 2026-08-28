"""B 端 v2.4：接收 C 的 /fetch 请求，经 WS 转发给 A。

本版相对 v1 的核心改进：
  - canonical_id 区分 ck-（显式 key）/ u-（裸请求）
  - CompletionStoreV2：按 protected 保护，TTL 内不可驱逐
  - reserve_protected() 在 dispatch 前预留容量
  - PendingEntry 用 result + Event，waiter 超时不污染共享状态
  - get_or_create_pending 原子操作，消除 TOCTOU
  - 条目数 + 字节预算双维度 admission
  - _tunnel_error_response 工厂统一错误响应格式

启动：
  python -m terminal_rl.tunnel_ws.relay_b_server_v24
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import sys
import time
import uuid
from typing import Any, Dict, Optional, Tuple

import uvicorn
from fastapi import Body, FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

# 【v2.4.1 修复 Issue 6】兼容直接执行 (`python relay_b_server_v24.py`) 与
# 模块化执行 (`python -m tunnel_ws.relay_b_server_v24`) 两种启动方式。
# 启动脚本 run_relay_b_server_v24.sh 当前用前者，relative import 在该模式下
# 会抛 "attempted relative import with no known parent package"。
try:
    from .persistence_v2 import (
        CacheCapacityError,
        CompletionPersistentStoreV2,
        estimate_response_budget,
    )
except ImportError:
    # 直接执行模式：把 tunnel_ws 的父目录加进 sys.path 后用绝对导入
    _HERE = os.path.dirname(os.path.abspath(__file__))
    _PARENT = os.path.dirname(_HERE)
    if _PARENT not in sys.path:
        sys.path.insert(0, _PARENT)
    from tunnel_ws.persistence_v2 import (  # type: ignore
        CacheCapacityError,
        CompletionPersistentStoreV2,
        estimate_response_budget,
    )


logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("kunlun.relay_b.v24")


# =====================
# 配置（全部环境变量）
# =====================
B_DB_PATH = os.environ.get("B_DB_PATH", "/var/lib/relay_b/state.db")
B_PENDING_MAX = int(os.environ.get("B_PENDING_MAX", "4096"))
B_PENDING_MAX_TOTAL_BYTES = int(
    os.environ.get("B_PENDING_MAX_TOTAL_BYTES", str(4 * 1024 ** 3))
)
B_COMPLETION_MAX = int(os.environ.get("B_COMPLETION_MAX", "10000"))
B_COMPLETION_MAX_TOTAL_BYTES = int(
    os.environ.get("B_COMPLETION_MAX_TOTAL_BYTES", str(8 * 1024 ** 3))
)
B_COMPLETION_TTL_BASE_S = int(os.environ.get("B_COMPLETION_TTL_BASE_S", "1800"))
B_TTL_AUTO_EXTEND_FACTOR = float(os.environ.get("B_TTL_AUTO_EXTEND_FACTOR", "2.0"))
B_TTL_AUTO_EXTEND_MAX_S = int(os.environ.get("B_TTL_AUTO_EXTEND_MAX_S", "28800"))
B_NO_WS_DEADLINE_S = int(os.environ.get("B_NO_WS_DEADLINE_S", "600"))
B_WAIT_GRACE_S = int(os.environ.get("B_WAIT_GRACE_S", "30"))
B_SWEEP_INTERVAL_S = int(os.environ.get("B_SWEEP_INTERVAL_S", "3600"))


def _now_ms() -> int:
    return int(time.time() * 1000)


def _compute_ttl(timeout_s: float) -> int:
    """E7 自适应 TTL。"""
    return min(
        B_TTL_AUTO_EXTEND_MAX_S,
        max(
            B_COMPLETION_TTL_BASE_S,
            int(timeout_s * B_TTL_AUTO_EXTEND_FACTOR),
        ),
    )


def _canonicalize(
    request: Request, payload: Dict[str, Any]
) -> Tuple[str, bool]:
    """返回 (canonical_id, protected)"""
    explicit_id = (
        str(payload["client_request_id"])
        if payload.get("client_request_id")
        else request.headers.get("idempotency-key")
    )
    if explicit_id:
        # 防误用：禁止 u- 前缀伪装
        if explicit_id.startswith("u-"):
            explicit_id = "forbidden-u-prefix-" + explicit_id
        return "ck-" + explicit_id, True
    return "u-" + uuid.uuid4().hex, False


def _build_ws_request(
    canonical_id: str, payload: Dict[str, Any]
) -> Dict[str, Any]:
    """把 /fetch payload 转成发给 A 的 WS 请求。"""
    return {
        "type": "http_request",
        "id": canonical_id,
        "method": (payload.get("method") or "GET").upper(),
        "url": payload.get("url"),
        "headers": payload.get("headers") or {},
        "body_b64": payload.get("body_b64"),
        "timeout_s": float(payload.get("timeout_s") or 30),
        "max_body_bytes": int(
            payload.get("max_body_bytes") or 2 * 1024 * 1024
        ),
    }


def _estimate_request_bytes(req: Dict[str, Any]) -> int:
    body_b64 = req.get("body_b64") or ""
    return len(body_b64) if isinstance(body_b64, str) else 0


def _build_envelope_response(envelope: Dict[str, Any]) -> JSONResponse:
    """A 回包 envelope → HTTP 响应。HTTP 总是 200（错误由 header/envelope 标识）。"""
    tunnel_error = envelope.get("tunnel_error")
    worker_status = envelope.get("status")
    headers: Dict[str, str] = {}
    if tunnel_error:
        headers["X-Tunnel-Status"] = "tunnel_error"
        headers["X-Tunnel-Error-Code"] = str(tunnel_error)
    elif isinstance(worker_status, int) and worker_status >= 400:
        headers["X-Tunnel-Status"] = "worker_error"
    else:
        headers["X-Tunnel-Status"] = "ok"
    if isinstance(worker_status, int):
        headers["X-Worker-Status"] = str(worker_status)
    return JSONResponse(content=envelope, status_code=200, headers=headers)


def _tunnel_error_envelope(
    request_id: Optional[str], status: int, code: str, detail: str,
) -> Dict[str, Any]:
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


def _tunnel_error_response(
    status: int, code: str, detail: str,
) -> JSONResponse:
    envelope = _tunnel_error_envelope(None, status, code, detail)
    return JSONResponse(
        content=envelope, status_code=status,
        headers={
            "X-Tunnel-Status": "tunnel_error",
            "X-Tunnel-Error-Code": code,
        },
    )


# =====================
# Pending entry（内存）
# =====================
class PendingEntry:
    """单条 pending 请求。result + Event 模型，wait_for 超时只取消 waiter 自己。"""

    __slots__ = ("req", "req_size", "result", "event", "created_ts", "generation")

    def __init__(self, req: Dict[str, Any], req_size: int) -> None:
        self.req = req
        self.req_size = req_size
        self.result: Optional[Any] = None
        self.event = asyncio.Event()
        self.created_ts = time.time()
        self.generation = uuid.uuid4().hex

    async def wait(self, timeout: float) -> Optional[Any]:
        try:
            await asyncio.wait_for(
                asyncio.shield(self.event.wait()), timeout=timeout,
            )
            return self.result
        except asyncio.TimeoutError:
            return None


class RelayState:
    """B 端 WS + pending 状态机。"""

    def __init__(self) -> None:
        self._ws_lock = asyncio.Lock()
        self._ws: Optional[WebSocket] = None
        self._ws_connected_at_ms: Optional[int] = None
        self._ws_lost_at: Optional[float] = time.time()
        self._client_id: Optional[str] = None

        self._ws_send_lock = asyncio.Lock()

        self._pending_lock = asyncio.Lock()
        self._pending: Dict[str, PendingEntry] = {}
        self._pending_total_bytes: int = 0

    def ws_offline_seconds(self) -> Optional[float]:
        if self._ws is not None:
            return None
        if self._ws_lost_at is None:
            return None
        return time.time() - self._ws_lost_at

    async def set_ws(
        self, ws: Optional[WebSocket], client_id: Optional[str] = None,
    ) -> None:
        async with self._ws_lock:
            old_ws = self._ws
            self._ws = ws
            self._client_id = client_id
            if ws is not None:
                self._ws_connected_at_ms = _now_ms()
                self._ws_lost_at = None
            else:
                self._ws_connected_at_ms = None
                if self._ws_lost_at is None:
                    self._ws_lost_at = time.time()
        if old_ws is not None and old_ws is not ws:
            try:
                await old_ws.close(code=1000, reason="superseded")
            except Exception:
                pass
        if ws is not None:
            asyncio.create_task(self.resend_all_pending())

    async def get_ws(self) -> Optional[WebSocket]:
        async with self._ws_lock:
            return self._ws

    async def send_to_a(self, payload: Dict[str, Any]) -> None:
        ws = await self.get_ws()
        if ws is None:
            raise RuntimeError("A websocket not connected")
        msg = json.dumps(payload, ensure_ascii=False)
        async with self._ws_send_lock:
            await ws.send_text(msg)

    async def ws_status(self) -> Dict[str, Any]:
        async with self._ws_lock:
            return {
                "connected": self._ws is not None,
                "connected_at_ms": self._ws_connected_at_ms,
                "client_id": self._client_id,
                "offline_s": self.ws_offline_seconds(),
            }

    async def get_or_create_pending(
        self,
        request_id: str,
        req: Dict[str, Any],
        *,
        max_pending: int,
        max_pending_bytes: int,
    ) -> Tuple[Optional[PendingEntry], str]:
        """原子操作。"""
        async with self._pending_lock:
            existing = self._pending.get(request_id)
            if existing is not None:
                return existing, "attached"
            req_size = _estimate_request_bytes(req)
            if (
                len(self._pending) >= max_pending
                or self._pending_total_bytes + req_size > max_pending_bytes
            ):
                return None, "overload"
            entry = PendingEntry(req=req, req_size=req_size)
            self._pending[request_id] = entry
            self._pending_total_bytes += req_size
            return entry, "created"

    async def attach_to_pending(
        self, request_id: str,
    ) -> Optional[PendingEntry]:
        async with self._pending_lock:
            return self._pending.get(request_id)

    async def pending_size(self) -> int:
        async with self._pending_lock:
            return len(self._pending)

    async def pending_bytes(self) -> int:
        async with self._pending_lock:
            return self._pending_total_bytes

    async def resolve_pending(
        self, request_id: str, payload: Any,
    ) -> None:
        """设 result/event，调度延迟清理。"""
        async with self._pending_lock:
            entry = self._pending.get(request_id)
        if entry is None:
            return
        if entry.result is None:
            entry.result = payload
            entry.event.set()
        asyncio.create_task(
            self._cleanup_pending_after(
                request_id,
                entry_generation=entry.generation,
                delay=5.0,
            )
        )

    async def _cleanup_pending_after(
        self, request_id: str, delay: float, entry_generation: str | None = None,
    ) -> None:
        await asyncio.sleep(delay)
        async with self._pending_lock:
            entry = self._pending.get(request_id)
            if entry is None:
                return
            if entry_generation is not None and entry.generation != entry_generation:
                return
            self._pending.pop(request_id, None)
            self._pending_total_bytes -= entry.req_size
            if self._pending_total_bytes < 0:
                self._pending_total_bytes = 0

    async def discard_pending(self, request_id: str) -> None:
        async with self._pending_lock:
            entry = self._pending.pop(request_id, None)
            if entry is not None:
                self._pending_total_bytes -= entry.req_size
                if self._pending_total_bytes < 0:
                    self._pending_total_bytes = 0

    async def resend_all_pending(self) -> None:
        ws = await self.get_ws()
        if ws is None:
            return
        async with self._pending_lock:
            reqs = [
                entry.req for entry in self._pending.values()
                if entry.result is None
            ]
        if reqs:
            logger.info("[B] resend pending requests=%d", len(reqs))
        for req in reqs:
            try:
                await self.send_to_a(req)
            except Exception:
                return


# =====================
# FastAPI app & state
# =====================
app = FastAPI(title="Kunlun Relay B v2.4", version="2.4.0")
state = RelayState()
completion_store = CompletionPersistentStoreV2(
    db_path=B_DB_PATH,
    max_items=B_COMPLETION_MAX,
    max_total_bytes=B_COMPLETION_MAX_TOTAL_BYTES,
)


async def _periodic_orphan_sweep() -> None:
    while True:
        await asyncio.sleep(B_SWEEP_INTERVAL_S)
        try:
            n = await completion_store.sweep_orphans()
            if n > 0:
                logger.warning("[B] swept %d orphan reservations", n)
        except Exception as e:
            logger.exception("[B] orphan sweep failed: %r", e)


@app.on_event("startup")
async def _on_startup() -> None:
    asyncio.create_task(_periodic_orphan_sweep())


@app.on_event("shutdown")
async def _on_shutdown() -> None:
    completion_store.close()


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "version": "2.4.0",
        "ws": await state.ws_status(),
        "pending": await state.pending_size(),
        "pending_bytes": await state.pending_bytes(),
        "completion_store": await completion_store.stats(),
    }


@app.websocket("/ws")
async def ws_from_a(websocket: WebSocket) -> None:
    await websocket.accept()
    client_id = (
        websocket.query_params.get("client_id")
        or websocket.headers.get("x-client-id")
        or "unknown"
    )
    await state.set_ws(websocket, client_id=client_id)
    logger.info("[B] WS connected client_id=%s", client_id)
    try:
        while True:
            msg = await websocket.receive_text()
            try:
                data = json.loads(msg)
            except json.JSONDecodeError:
                continue

            if data.get("type") != "http_response":
                continue
            rid = data.get("id")
            if not rid:
                continue

            rid = str(rid)
            logger.info("[B] recv http_response id=%s", rid)

            # 按 entry.req.timeout_s 决定 TTL；若 entry 已清理则用 BASE
            entry = await state.attach_to_pending(rid)
            if entry is not None:
                req_timeout = float(entry.req.get("timeout_s", 30))
                ttl_s = _compute_ttl(req_timeout)
            else:
                ttl_s = B_COMPLETION_TTL_BASE_S

            protected = rid.startswith("ck-")

            # 兼容旧版 A envelope：补齐必要字段
            if "tunnel_error" not in data:
                data["tunnel_error"] = None
                data["error_detail"] = None
            if "status" not in data:
                data["status"] = 599  # 非常规 envelope，标记为 tunnel internal

            # v2.4.2: A 端 transient 错误（tunnel_error 非空）不写 completion cache。
            # v2.4.4 扩展：同时把"真 worker 5xx"也排除——上游反向代理偶尔会
            # 返 502/503/504 with body=空，A.handle_request 走的是成功路径，
            # envelope.tunnel_error=None 但 envelope.status=5xx。这种 transient
            # 5xx 没理由被 cache 30 分钟，否则同一 idem_key retry 全部 cache-hit
            # 锁死同一 5xx。worker 端 exec_tool_singleflight 按 (lease_id, idem_key)
            # 兜底，retry 安全；4xx（business error）继续缓存（确定性失败）。
            tunnel_err = data.get("tunnel_error")
            _data_status = data.get("status")
            _is_transient_5xx = (
                isinstance(_data_status, int) and _data_status >= 500
            )
            if tunnel_err or _is_transient_5xx:
                logger.warning(
                    "[B] skip cache for transient response id=%s tunnel_error=%s "
                    "status=%s detail=%s",
                    rid, tunnel_err, _data_status,
                    str(data.get("error_detail") or "")[:200],
                )
                if protected:
                    # 释放 dispatch 前 reserve_protected 占的空间
                    await completion_store.release_reservation(rid)
                # 仍要 resolve in-flight 的 /fetch 等待者，并 ack A 防止重发
                await state.resolve_pending(rid, data)
                # v2.4.4: transient 错误的 pending entry 立刻清掉，
                # 不留 5s 延迟清理窗口；否则窗口内的 retry 会 attach 到这条
                # 已 resolved 的 pending entry，立刻拿到 cached 5xx 而不是
                # 走 fresh dispatch。
                await state.discard_pending(rid)
                try:
                    await state.send_to_a({"type": "http_ack", "id": rid})
                except Exception:
                    pass
                continue

            # 先落盘 completion，再 resolve pending，最后 ack A
            try:
                await completion_store.put_completion(
                    rid, data, ttl_s=ttl_s, protected=protected,
                )
            except CacheCapacityError as e:
                # 不 ack A；A 继续保留未 ack response 等后续补发
                err_env = _tunnel_error_envelope(
                    rid, 503, "tunnel:cache_full",
                    f"B completion store full; A will resend: {e}",
                )
                await state.resolve_pending(rid, err_env)
                continue

            await state.resolve_pending(rid, data)
            try:
                await state.send_to_a({"type": "http_ack", "id": rid})
            except Exception:
                pass
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.warning("[B] WS error: %r", e)
    finally:
        async with state._ws_lock:
            if state._ws is websocket:
                state._ws = None
                state._ws_connected_at_ms = None
                state._ws_lost_at = time.time()
        logger.info("[B] WS disconnected client_id=%s", client_id)


@app.post("/fetch")
async def fetch_via_a(
    request: Request, payload: Dict[str, Any] = Body(...),
) -> JSONResponse:
    """C → B 入口。按 v2.4 §5.9.7 处理顺序。"""

    # Step 1: 解析 + canonical_id
    url = payload.get("url")
    if not url or not isinstance(url, str):
        return _tunnel_error_response(
            400, "tunnel:bad_request", "Missing url",
        )

    timeout_s = float(payload.get("timeout_s") or 30)
    max_body_bytes = int(
        payload.get("max_body_bytes") or 2 * 1024 * 1024
    )
    body_b64 = payload.get("body_b64")
    if body_b64 is not None and not isinstance(body_b64, str):
        return _tunnel_error_response(
            400, "tunnel:bad_request",
            "body_b64 must be base64 string",
        )

    canonical_id, protected = _canonicalize(request, payload)
    start_ms = _now_ms()

    # Step 2: completion cache
    cached = await completion_store.get(canonical_id)
    if cached is not None:
        logger.info(
            "[B] /fetch cache-hit id=%s cost_ms=%d",
            canonical_id, _now_ms() - start_ms,
        )
        return _build_envelope_response(cached)

    # Step 3: attach pending
    existing_entry = await state.attach_to_pending(canonical_id)
    if existing_entry is not None:
        logger.info("[B] /fetch attach id=%s", canonical_id)
        resp = await existing_entry.wait(timeout=timeout_s + B_WAIT_GRACE_S)
        if resp is None:
            return _tunnel_error_response(
                504, "tunnel:b_wait_timeout",
                f"B waited {timeout_s + B_WAIT_GRACE_S}s for A response",
            )
        return _build_envelope_response(resp)

    # Step 4: admission —— WS 离线检查
    offline_s = state.ws_offline_seconds()
    if offline_s is not None and offline_s > B_NO_WS_DEADLINE_S:
        return _tunnel_error_response(
            503, "tunnel:no_ws",
            f"A websocket offline for {offline_s:.0f}s",
        )

    # Step 5: protected 请求先 reserve completion 容量
    ttl_s = _compute_ttl(timeout_s)
    budget_bytes = estimate_response_budget(max_body_bytes)
    if protected:
        try:
            await completion_store.reserve_protected(
                canonical_id, budget_bytes, ttl_s=ttl_s,
            )
        except CacheCapacityError as e:
            return _tunnel_error_response(
                503, "tunnel:cache_full", str(e),
            )

    # Step 6: 原子 get_or_create_pending
    req = _build_ws_request(canonical_id, payload)
    entry, status = await state.get_or_create_pending(
        canonical_id, req,
        max_pending=B_PENDING_MAX,
        max_pending_bytes=B_PENDING_MAX_TOTAL_BYTES,
    )
    if status == "overload":
        if protected:
            await completion_store.release_reservation(canonical_id)
        return _tunnel_error_response(
            503, "tunnel:overload",
            f"Pending queue full (>={B_PENDING_MAX})",
        )

    logger.info(
        "[B] /fetch %s id=%s timeout_s=%.0f",
        status, canonical_id, timeout_s,
    )

    # Step 7: send_to_a（仅 created 路径）
    if status == "created":
        try:
            await state.send_to_a(req)
        except Exception as e:
            await state.discard_pending(canonical_id)
            if protected:
                await completion_store.release_reservation(canonical_id)
            logger.warning(
                "[B] send_to_a failed id=%s: %r", canonical_id, e,
            )
            return _tunnel_error_response(
                503, "tunnel:no_ws",
                f"send_to_a failed: {e!r}",
            )

    # Step 8: 等待结果
    assert entry is not None
    resp = await entry.wait(timeout=timeout_s + B_WAIT_GRACE_S)
    cost_ms = _now_ms() - start_ms
    if resp is None:
        logger.warning(
            "[B] /fetch timeout id=%s cost_ms=%d", canonical_id, cost_ms,
        )
        return _tunnel_error_response(
            504, "tunnel:b_wait_timeout",
            f"B waited {timeout_s + B_WAIT_GRACE_S}s for A response",
        )

    logger.info(
        "[B] /fetch done id=%s cost_ms=%d status=%s",
        canonical_id, cost_ms, resp.get("status") if isinstance(resp, dict) else None,
    )
    # cache 写入主要在 ws_from_a 里做；这里兜底再写一次保证幂等。
    #
    # v2.4.5: 兜底 put_completion 必须跟 ws_from_a 的 v2.4.2/v2.4.4 skip 条件
    # 完全对称 —— transient 错误（tunnel_error 非空 或 status>=5xx）不写 cache。
    # 否则 ws_from_a 刚 skip 了，这里又把它写回去，retry 仍然 cache-hit 锁死同一个 5xx，
    # 等价于 v2.4.4 修复未生效。
    _resp_status = resp.get("status") if isinstance(resp, dict) else None
    _resp_is_transient = (
        (isinstance(resp, dict) and resp.get("tunnel_error"))
        or (isinstance(_resp_status, int) and _resp_status >= 500)
    )
    if _resp_is_transient:
        logger.warning(
            "[B] /fetch defensive: skip cache for transient resp id=%s "
            "tunnel_error=%s status=%s",
            canonical_id,
            resp.get("tunnel_error") if isinstance(resp, dict) else None,
            _resp_status,
        )
        if protected:
            # 跟 ws_from_a 路径对称：释放 reserve_protected 占的容量，防止泄漏。
            # release_reservation 仅删除 state='reserved'；ws_from_a 已经 release
            # 过的话，这里就是 no-op。
            try:
                await completion_store.release_reservation(canonical_id)
            except Exception:
                pass
    else:
        try:
            await completion_store.put_completion(
                canonical_id, resp, ttl_s=ttl_s, protected=protected,
            )
        except CacheCapacityError:
            # 已在 ws_from_a 的错误路径处理；此处静默
            pass
    return _build_envelope_response(resp)


if __name__ == "__main__":
    host = os.environ.get("B_HOST", "0.0.0.0")
    port = int(os.environ.get("B_PORT", "8097"))
    logger.info(
        "B relay server v2.4 listening on http://%s:%d (ws:/ws, fetch:/fetch)",
        host, port,
    )
    uvicorn.run(app, host=host, port=port)
