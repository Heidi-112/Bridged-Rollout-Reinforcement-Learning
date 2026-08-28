from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field
from typing import Any


def _csv(value: str | None) -> list[str]:
    return [x.strip().rstrip("/") for x in (value or "").split(",") if x.strip()]


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _guess_host() -> str:
    # Sync from BroRL relay design: the advertised ProxyServer address has only
    # two sources.  Operators may set the B-reachable node IP explicitly;
    # otherwise use the current process node's routable IP.  Do not use Ray
    # metadata or SLIME_HEAD_HOST here, because they may describe a different
    # node from the process that owns this ProxyServer.
    host = os.getenv("BRO_PROXY_ADVERTISE_HOST")
    if host:
        return host
    try:
        addresses = socket.getaddrinfo(
            socket.gethostname(),
            None,
            family=socket.AF_INET,
            type=socket.SOCK_STREAM,
        )
        for item in addresses:
            candidate = str(item[4][0])
            if candidate and not candidate.startswith("127.") and candidate != "0.0.0.0":
                return candidate
    except (OSError, IndexError):
        pass
    return "127.0.0.1"


@dataclass(frozen=True)
class BroConfig:
    """Environment-backed BroRL runtime config.

    CLI changes are deliberately avoided so BroRL stays a normal slime example.
    """

    proxy_host: str = "0.0.0.0"
    proxy_port: int = 0
    proxy_advertise_host: str = field(default_factory=_guess_host)

    sglang_url: str = ""
    model_served: str = ""
    max_context_tokens: int = 0
    rollout_timeout_s: float = 1800.0
    relay_margin_s: float = 5.0
    min_remote_timeout_s: float = 10.0
    session_ttl_margin_s: float = 300.0
    fetch_transport_timeout_s: float = 30.0
    tunnel_fetch_max_retries: int = 3
    tunnel_fetch_retry_base_s: float = 0.5
    tunnel_fetch_retry_max_s: float = 5.0
    tunnel_fetch_max_body_bytes: int = 8 * 1024 * 1024
    active_session_ttl_s: float = 2100.0
    export_style: str = "per_turn"
    discount_factor: float = 1.0

    connectivity_mode: str = "relay"
    roll_agent_access_mode: str = "relay_proxy"
    roll_addrs: tuple[str, ...] = ()
    tunnel_b_fetch_url: str = ""
    tunnel_relay_auth: str | None = None
    callback_relay_base_url: str = ""
    callback_relay_register_url: str = ""
    callback_relay_close_url: str = ""
    callback_relay_auth: str | None = None
    callback_relay_ttl_s: float = 2400.0
    callback_relay_complete_ttl_s: float = 1800.0
    callback_relay_ttl_margin_s: float = 300.0
    callback_register_max_retries: int = 3
    callback_register_retry_base_s: float = 0.5
    callback_close_max_retries: int = 3
    relay_loopback_ok: bool = False

    tool_parser: str | None = None
    reasoning_parser: str | None = None

    max_concurrent_rollouts: int = 0
    concurrency_backend: str = "none"
    concurrency_fail_open: bool = False

    @classmethod
    def from_env(cls, args: Any | None = None) -> "BroConfig":
        sglang_url = os.getenv("BRO_SGLANG_URL")
        if not sglang_url and args is not None:
            host = getattr(args, "sglang_router_ip", None)
            port = getattr(args, "sglang_router_port", None)
            if host and port:
                sglang_url = f"http://{host}:{port}"
        if not sglang_url:
            sglang_url = "http://127.0.0.1:30000"

        model = os.getenv("BRO_MODEL") or (getattr(args, "hf_checkpoint", "") if args is not None else "")
        max_context = _int_env("BRO_MAX_CONTEXT_TOKENS", 0)
        if not max_context and args is not None:
            max_context = int(getattr(args, "rollout_max_context_len", 0) or 0)

        mode = os.getenv("BRO_CONNECTIVITY_MODE", "relay").strip().lower()
        if mode not in {"relay", "direct"}:
            raise ValueError("BRO_CONNECTIVITY_MODE must be 'relay' or 'direct'")

        roll_addrs = tuple(_csv(os.getenv("BRO_ROLL_ADDRS")))
        if not roll_addrs:
            roll_addrs = ("http://127.0.0.1:18080",)

        cfg = cls(
            proxy_host=os.getenv("BRO_PROXY_HOST", "0.0.0.0"),
            proxy_port=_int_env("BRO_PROXY_PORT", 0),
            proxy_advertise_host=_guess_host(),
            sglang_url=sglang_url.rstrip("/"),
            model_served=model,
            max_context_tokens=max_context,
            rollout_timeout_s=_float_env("BRO_ROLLOUT_TIMEOUT_S", 1800.0),
            relay_margin_s=_float_env("BRO_RELAY_MARGIN_S", 5.0),
            min_remote_timeout_s=_float_env("BRO_MIN_REMOTE_TIMEOUT_S", 10.0),
            session_ttl_margin_s=_float_env("BRO_SESSION_TTL_MARGIN_S", 300.0),
            fetch_transport_timeout_s=_float_env("BRO_FETCH_TRANSPORT_TIMEOUT_S", 30.0),
            tunnel_fetch_max_retries=_int_env("BRO_TUNNEL_FETCH_MAX_RETRIES", 3),
            tunnel_fetch_retry_base_s=_float_env("BRO_TUNNEL_FETCH_RETRY_BASE_S", 0.5),
            tunnel_fetch_retry_max_s=_float_env("BRO_TUNNEL_FETCH_RETRY_MAX_S", 5.0),
            tunnel_fetch_max_body_bytes=_int_env("BRO_TUNNEL_FETCH_MAX_BODY_BYTES", 8 * 1024 * 1024),
            active_session_ttl_s=_float_env("BRO_ACTIVE_SESSION_TTL_S", 2100.0),
            export_style=os.getenv("BRO_EXPORT_STYLE", "per_turn"),
            discount_factor=_float_env("BRO_DISCOUNT_FACTOR", 1.0),
            connectivity_mode=mode,
            roll_agent_access_mode=os.getenv("BRO_ROLL_AGENT_ACCESS_MODE", "relay_proxy").strip().lower(),
            roll_addrs=roll_addrs,
            tunnel_b_fetch_url=(os.getenv("BRO_TUNNEL_B_FETCH_URL") or "").rstrip("/"),
            tunnel_relay_auth=os.getenv("BRO_TUNNEL_RELAY_AUTH") or None,
            callback_relay_base_url=(os.getenv("BRO_CALLBACK_RELAY_BASE_URL") or "").rstrip("/"),
            callback_relay_register_url=(os.getenv("BRO_CALLBACK_RELAY_REGISTER_URL") or "").rstrip("/"),
            callback_relay_close_url=(os.getenv("BRO_CALLBACK_RELAY_CLOSE_URL") or "").rstrip("/"),
            callback_relay_auth=os.getenv("BRO_CALLBACK_RELAY_AUTH") or None,
            callback_relay_ttl_s=_float_env("BRO_CALLBACK_RELAY_TTL_S", 2400.0),
            callback_relay_complete_ttl_s=_float_env("BRO_CALLBACK_RELAY_COMPLETE_TTL_S", 1800.0),
            callback_relay_ttl_margin_s=_float_env("BRO_CALLBACK_RELAY_TTL_MARGIN_S", 300.0),
            callback_register_max_retries=_int_env("BRO_CALLBACK_REGISTER_MAX_RETRIES", 3),
            callback_register_retry_base_s=_float_env("BRO_CALLBACK_REGISTER_RETRY_BASE_S", 0.5),
            callback_close_max_retries=_int_env("BRO_CALLBACK_CLOSE_MAX_RETRIES", 3),
            relay_loopback_ok=_bool_env("BRO_RELAY_LOOPBACK_OK", False),
            tool_parser=os.getenv("BRO_TOOL_PARSER") or None,
            reasoning_parser=os.getenv("BRO_REASONING_PARSER") or None,
            max_concurrent_rollouts=_int_env("BRO_MAX_CONCURRENT_ROLLOUTS", 0),
            concurrency_backend=os.getenv("BRO_CONCURRENCY_BACKEND", "none").strip().lower(),
            concurrency_fail_open=_bool_env("BRO_CONCURRENCY_FAIL_OPEN", False),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.export_style not in {"per_turn", "concat"}:
            raise ValueError("BRO_EXPORT_STYLE must be 'per_turn' or 'concat'")
        if self.rollout_timeout_s <= 0:
            raise ValueError("BRO_ROLLOUT_TIMEOUT_S must be positive")
        if not (0 <= self.relay_margin_s < self.rollout_timeout_s):
            raise ValueError("BRO_RELAY_MARGIN_S must be >=0 and less than rollout timeout")
        if self.fetch_transport_timeout_s <= 0:
            raise ValueError("BRO_FETCH_TRANSPORT_TIMEOUT_S must be positive")
        if self.session_ttl_margin_s < 0 or self.callback_relay_ttl_margin_s < 0:
            raise ValueError("BRO_*_TTL_MARGIN_S must be >= 0")
        if self.tunnel_fetch_max_retries < 1:
            raise ValueError("BRO_TUNNEL_FETCH_MAX_RETRIES must be >= 1")
        if self.tunnel_fetch_retry_base_s < 0 or self.tunnel_fetch_retry_max_s < 0:
            raise ValueError("BRO_TUNNEL_FETCH_RETRY_BASE_S and BRO_TUNNEL_FETCH_RETRY_MAX_S must be >= 0")
        if self.tunnel_fetch_max_body_bytes <= 0:
            raise ValueError("BRO_TUNNEL_FETCH_MAX_BODY_BYTES must be positive")
        if self.callback_register_max_retries < 1 or self.callback_close_max_retries < 1:
            raise ValueError("BRO_CALLBACK_*_MAX_RETRIES must be >= 1")
        if self.callback_register_retry_base_s < 0:
            raise ValueError("BRO_CALLBACK_REGISTER_RETRY_BASE_S must be >= 0")
        if self.connectivity_mode == "relay" and not self.tunnel_b_fetch_url:
            raise ValueError("relay mode requires BRO_TUNNEL_B_FETCH_URL")
        if self.connectivity_mode == "relay" and not self.callback_relay_base_url and not self.relay_loopback_ok:
            raise ValueError("relay mode requires BRO_CALLBACK_RELAY_BASE_URL unless BRO_RELAY_LOOPBACK_OK=1")
        if self.connectivity_mode == "relay" and not self.callback_relay_register_url and not self.relay_loopback_ok:
            raise ValueError("relay mode requires BRO_CALLBACK_RELAY_REGISTER_URL unless BRO_RELAY_LOOPBACK_OK=1")
        if self.roll_agent_access_mode not in {"relay_proxy", "direct_proxy", "direct_bypass"}:
            raise ValueError("BRO_ROLL_AGENT_ACCESS_MODE must be relay_proxy, direct_proxy, or direct_bypass")
        if self.connectivity_mode == "relay" and self.roll_agent_access_mode != "relay_proxy":
            raise ValueError("relay connectivity requires BRO_ROLL_AGENT_ACCESS_MODE=relay_proxy")
        if self.connectivity_mode == "direct" and self.roll_agent_access_mode == "relay_proxy":
            raise ValueError("direct connectivity requires BRO_ROLL_AGENT_ACCESS_MODE=direct_proxy or direct_bypass")

    def direct_proxy_root(self, bound_port: int) -> str:
        return f"http://{self.proxy_advertise_host}:{bound_port}"
