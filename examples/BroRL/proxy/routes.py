from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Any

from slime.agent.trajectory import TurnRecord

from .token_cache import TokenCache

_SID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,256}$")


@dataclass
class SessionResult:
    status: str
    reward: float | dict[str, Any] | None = None
    error_kind: str | None = None
    terminal: bool = False
    cleanup_ok: bool | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionState:
    sid: str
    rollout_id: str
    sampling_defaults: dict[str, Any]
    max_context_tokens: int
    created_at: float = field(default_factory=time.time)
    ttl_s: float = 1800.0
    token_cache: TokenCache = field(default_factory=TokenCache)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    completed: asyncio.Event = field(default_factory=asyncio.Event)
    status: str = "running"
    reward: float | dict[str, Any] | None = None
    error_kind: str | None = None
    cleanup_ok: bool | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    closed: bool = False

    def expired(self) -> bool:
        return time.time() - self.created_at > self.ttl_s

    def result(self) -> SessionResult:
        return SessionResult(
            status=self.status,
            reward=self.reward,
            error_kind=self.error_kind,
            terminal=self.status in {"completed", "failed", "cancelled"},
            cleanup_ok=self.cleanup_ok,
            metrics=dict(self.metrics),
        )


@dataclass
class CompleteAckEntry:
    created_at: float
    sid_hash: str
    rollout_id: str
    body: dict[str, Any]


def sid_hash(sid: str) -> str:
    return hashlib.sha256(sid.encode("utf-8")).hexdigest()[:12]


class SessionRegistry:
    def __init__(self, *, complete_ack_ttl_s: float = 1800.0) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._complete_ack: dict[str, CompleteAckEntry] = {}
        self.complete_ack_ttl_s = float(complete_ack_ttl_s)

    def register(
        self,
        sid: str,
        rollout_id: str,
        *,
        sampling_defaults: dict[str, Any],
        max_context_tokens: int,
        ttl_s: float,
    ) -> None:
        if not _SID_RE.match(sid):
            raise ValueError("invalid session id")
        if sid in self._sessions:
            raise ValueError(f"session {sid!r} is already registered")
        self._sessions[sid] = SessionState(
            sid=sid,
            rollout_id=rollout_id,
            sampling_defaults=dict(sampling_defaults or {}),
            max_context_tokens=int(max_context_tokens or 0),
            ttl_s=float(ttl_s),
        )

    def get_required(self, sid: str) -> SessionState:
        state = self._sessions.get(sid)
        if state is None:
            raise KeyError(sid)
        if state.closed or state.expired():
            raise RuntimeError("session is closed")
        return state

    def get(self, sid: str) -> SessionState | None:
        return self._sessions.get(sid)

    def pop(self, sid: str) -> list[TurnRecord]:
        state = self._sessions.pop(sid, None)
        if state is None:
            return []
        state.closed = True
        state.completed.set()
        return state.token_cache.turns()

    def mark_complete(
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
        state = self.get_required(sid)
        if rollout_id and rollout_id != state.rollout_id:
            raise ValueError("rollout_id mismatch")
        if state.status in {"completed", "failed", "cancelled"}:
            return state.result()
        if status not in {"completed", "failed", "cancelled"}:
            raise ValueError("terminal status must be completed/failed/cancelled")
        state.status = status
        state.reward = reward
        state.error_kind = error_kind
        state.cleanup_ok = cleanup_ok
        state.metrics = dict(metrics or {})
        state.completed.set()
        return state.result()

    def complete_with_ack(
        self,
        sid: str,
        *,
        rollout_id: str,
        ack_key: str,
        status: str,
        reward: float | dict[str, Any] | None,
        error_kind: str | None = None,
        cleanup_ok: bool | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        state = self.get_required(sid)
        if rollout_id != state.rollout_id:
            raise ValueError("rollout_id mismatch")
        if status not in {"completed", "failed", "cancelled"}:
            raise ValueError("terminal status must be completed/failed/cancelled")

        if state.status not in {"completed", "failed", "cancelled"}:
            state.status = status
            state.reward = reward
            state.error_kind = error_kind
            state.cleanup_ok = cleanup_ok
            state.metrics = dict(metrics or {})

        response = {"ok": True, "status": state.status, "rollout_id": rollout_id}
        # Sync from BroRL retry design: commit the /rl/complete replay ack
        # before waking generate(), so retries after finish_route/pop can replay.
        self._complete_ack[ack_key] = CompleteAckEntry(
            created_at=time.time(),
            sid_hash=sid_hash(sid),
            rollout_id=rollout_id,
            body=response,
        )
        state.completed.set()
        return dict(response)

    async def wait(self, sid: str, timeout_s: float | None) -> SessionResult:
        state = self.get_required(sid)
        if timeout_s is None:
            await state.completed.wait()
        else:
            await asyncio.wait_for(state.completed.wait(), timeout=timeout_s)
        return state.result()

    def ack_lookup(self, key: str, *, sid: str, rollout_id: str) -> dict[str, Any] | None:
        item = self._complete_ack.get(key)
        if item is None:
            return None
        if time.time() - item.created_at > self.complete_ack_ttl_s:
            self._complete_ack.pop(key, None)
            return None
        if item.sid_hash != sid_hash(sid) or item.rollout_id != rollout_id:
            raise ValueError("complete ack key mismatch")
        return dict(item.body)

    def ack_store(self, key: str, body: dict[str, Any]) -> None:
        raise NotImplementedError("use complete_with_ack")

    def gc(self) -> None:
        now = time.time()
        for key, entry in list(self._complete_ack.items()):
            if now - entry.created_at > self.complete_ack_ttl_s:
                self._complete_ack.pop(key, None)
        for sid, state in list(self._sessions.items()):
            if state.expired():
                state.closed = True
                state.status = "cancelled"
                state.error_kind = "session_ttl_expired"
                state.completed.set()
                self._sessions.pop(sid, None)
