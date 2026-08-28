"""tunnel_ws 的 C 端轻量 SDK（参考实现，**单文件可直接拷贝到任意项目使用**）。

═══════════════════════════════════════════════════════════════════════════
  本文件定位
═══════════════════════════════════════════════════════════════════════════
tunnel_ws 是一个**网络服务**（B 端 HTTP/WebSocket server + A 端 client），
而不是一个 Python 库。任何应用接入 tunnel 时**首选纯 HTTP 协议**（详见
tunnel_usage_guide.md §6 "通用 C 端应用接入指南"），无需引用本文件。

本文件是为了节省 Python 应用调用方"自己写一遍 X-Tunnel-* header 解析 +
异常分类"的工作量，提供一个 **180 行、零 tunnel_ws 内部依赖** 的参考 SDK：

  - 唯一第三方依赖：httpx
  - 可选依赖：slime.utils.http_utils（用于复用 http_client；没有也能跑）
  - 不 import tunnel_ws 任何其他模块

使用方式（任选其一）：
  A. **拷贝**：把本文件复制到你的项目（与你的业务代码同级），
     然后 `from tunnel_client import post_raw, classify_response`。
     这种方式让你的项目完全摆脱 tunnel_ws 依赖。
  B. **就地 import**（仅当你的项目和 tunnel_ws 在同一 PYTHONPATH 下）：
     `from tunnel_ws.tunnel_client import post_raw, classify_response`。

如果你不写 Python 或追求"零依赖"，**完全不需要本文件**——直接按
tunnel_usage_guide.md §6 列的 HTTP 协议规范，用任意 HTTP client 调
B 的 /fetch 接口即可。
═══════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
from typing import AbstractSet, Any, Dict, Optional, Tuple

import httpx


logger = logging.getLogger("kunlun.tunnel.client")


# 与 slime.utils.http_utils 共用的全局 http client；如果 slime 那边已经 init 过就复用
_http_client: Optional[httpx.AsyncClient] = None


def _get_client() -> httpx.AsyncClient:
    """懒初始化 http client；优先复用 slime 的，否则创建独立实例。"""
    global _http_client
    if _http_client is not None:
        return _http_client
    try:
        import slime.utils.http_utils as _hu  # type: ignore
        slime_client = getattr(_hu, "_http_client", None)
        if slime_client is not None:
            _http_client = slime_client
            # slime_client 不是 None（上面已检查）
            assert _http_client is not None
            return _http_client
    except Exception:
        pass
    _http_client = httpx.AsyncClient(
        limits=httpx.Limits(max_connections=4096),
        timeout=httpx.Timeout(None),
    )
    return _http_client


# =====================
# 异常类型
# =====================
class TunnelError(RuntimeError):
    """tunnel 自身错（限流/无 WS/超时），上游看到应退避重试。
    继承 RuntimeError：旧的 `except RuntimeError` 兜底仍能接住。
    """

    def __init__(self, code: str, detail: str, status: int = 503) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.status = status


class WorkerUnreachableError(TunnelError):
    """A 端访问 worker 失败（连不上/超时）——worker 侧故障。"""

    def __init__(self, code: str, detail: str, status: int = 502) -> None:
        super().__init__(code, detail, status)


# =====================
# post_raw：不 raise_for_status，返回 (status, headers, body)
# =====================
async def post_raw(
    url: str,
    payload: Optional[Dict[str, Any]],
    *,
    max_retries: int = 1,
    retry_on_status: AbstractSet[int] = frozenset({503, 504}),
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, str], Any]:
    """返回 (status_code, headers, parsed_body)；不 raise_for_status。

    与 slime.utils.http_utils.post 的差异：
      - 返回完整三元组，由调用方解析
      - 只在 retry_on_status 上重试（默认 503/504；tunnel 级可重试）
      - 其他状态（2xx/4xx/worker 5xx）透传给上层业务
      - header 完整保留
    """
    client = _get_client()
    effective_headers = dict(headers) if headers else {}

    last_exc: Optional[BaseException] = None
    for attempt in range(1, max_retries + 1):
        response = None
        try:
            response = await client.post(
                url, json=payload or {}, headers=effective_headers,
            )
            content = await response.aread()
            try:
                body = json.loads(content) if content else None
            except json.JSONDecodeError:
                if isinstance(content, bytes):
                    body = content.decode(errors="replace")
                else:
                    body = content

            if response.status_code in retry_on_status and attempt < max_retries:
                logger.info(
                    "[post_raw] tunnel retryable status=%d attempt=%d/%d url=%s",
                    response.status_code, attempt, max_retries, url,
                )
                last_exc = None
                await asyncio.sleep(min(1.0 * attempt, 10.0) + random.uniform(0, 0.5))
                continue
            return (
                response.status_code,
                {k.lower(): v for k, v in response.headers.items()},
                body,
            )
        except (httpx.NetworkError, httpx.TimeoutException) as e:
            last_exc = e
            if attempt < max_retries:
                logger.info(
                    "[post_raw] network error %r attempt=%d/%d url=%s",
                    e, attempt, max_retries, url,
                )
                await asyncio.sleep(min(1.0 * attempt, 10.0) + random.uniform(0, 0.5))
                continue
            raise
        finally:
            if response is not None:
                try:
                    await response.aclose()
                except Exception:
                    pass
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("post_raw: unreachable")


# =====================
# classify_response：根据三元组抛异常或返回 body
# =====================
def classify_response(
    status: int, headers: Dict[str, str], body: Any,
) -> Any:
    """统一错误分类。返回 body 或抛 TunnelError / WorkerUnreachableError。

    规则：
      - X-Tunnel-Status=tunnel_error → TunnelError 或 WorkerUnreachableError
      - body.ok==False + body.error → RuntimeError（业务错，与 v1 行为一致）
      - status ≥ 400 且非 ok=false → RuntimeError
      - 其他 → 透传 body
    """
    tunnel_status = headers.get("x-tunnel-status", "ok").lower()
    tunnel_code = headers.get("x-tunnel-error-code")

    if tunnel_status == "tunnel_error":
        detail = ""
        if isinstance(body, dict):
            detail = str(body.get("error_detail") or body.get("error") or "")
        if tunnel_code and tunnel_code.startswith("worker_"):
            raise WorkerUnreachableError(tunnel_code, detail, status=status)
        raise TunnelError(
            tunnel_code or "tunnel:unknown", detail, status=status,
        )

    # 业务失败：body.ok == False（v1 兼容）
    if isinstance(body, dict) and body.get("ok") is False:
        err = str(body.get("error", "unknown error"))
        raise RuntimeError(err)

    if status >= 400:
        raise RuntimeError(f"HTTP {status}: {body}")

    return body
