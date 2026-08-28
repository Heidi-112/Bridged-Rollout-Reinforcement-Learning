"""Single-host, cross-process phase gate backed by Linux flock slots."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import socket
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Mapping


class PhaseGateError(RuntimeError):
    """Base error for phase gate failures."""


class PhaseGateConfigError(PhaseGateError):
    """Raised when gate configuration is unsafe or inconsistent."""


class PhaseGateTimeout(PhaseGateError):
    """Raised when no slot becomes available before the wait deadline."""


@dataclass(frozen=True)
class PhaseGateConfig:
    scope: str
    limit: int
    wait_timeout_s: float
    poll_interval_s: float
    root_dir: Path
    event_log: Path


@dataclass
class PhaseLease:
    scope: str
    slot_index: int
    owner_id: str
    fd: int
    event_log: Path
    acquired_monotonic: float
    wait_s: float
    released: bool = False


@dataclass
class NullPhaseLease:
    scope: str
    owner_id: str
    released: bool = False


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise PhaseGateConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise PhaseGateConfigError(f"{name} must be a number, got {raw!r}") from exc


def load_phase_gate_config(scope: str) -> PhaseGateConfig:
    if scope != "agent_setup":
        raise PhaseGateConfigError(f"unsupported phase gate scope: {scope!r}")

    project_root = Path(__file__).resolve().parents[1]
    config = PhaseGateConfig(
        scope=scope,
        limit=_env_int("ROLL_HARBOR_AGENT_SETUP_MAX_CONCURRENT", 0),
        wait_timeout_s=_env_float(
            "ROLL_HARBOR_AGENT_SETUP_GATE_WAIT_TIMEOUT_S", 3300.0
        ),
        poll_interval_s=_env_float("ROLL_HARBOR_PHASE_GATE_POLL_INTERVAL_S", 0.2),
        root_dir=Path(
            os.getenv(
                "ROLL_HARBOR_PHASE_GATE_ROOT",
                "/run/lock/roll-harbor-phase-gates",
            )
        ),
        event_log=Path(
            os.getenv(
                "ROLL_HARBOR_PHASE_GATE_EVENT_LOG",
                str(project_root / "logs" / "phase_gate_events.jsonl"),
            )
        ),
    )
    if config.limit < 0:
        raise PhaseGateConfigError(
            "ROLL_HARBOR_AGENT_SETUP_MAX_CONCURRENT must be >= 0"
        )
    if config.limit > 4096:
        raise PhaseGateConfigError(
            "ROLL_HARBOR_AGENT_SETUP_MAX_CONCURRENT must be <= 4096"
        )
    if config.wait_timeout_s <= 0:
        raise PhaseGateConfigError(
            "ROLL_HARBOR_AGENT_SETUP_GATE_WAIT_TIMEOUT_S must be > 0"
        )
    if config.poll_interval_s <= 0:
        raise PhaseGateConfigError("ROLL_HARBOR_PHASE_GATE_POLL_INTERVAL_S must be > 0")
    return config


def make_owner_id(scope: str, rollout_id: str | None) -> str:
    safe_rollout_id = (rollout_id or "unknown-rollout").replace("/", "_")
    return (
        f"{scope}:{safe_rollout_id}:{socket.gethostname()}:{os.getpid()}:"
        f"{uuid.uuid4().hex[:12]}"
    )


def _reject_symlink(path: Path) -> None:
    if path.is_symlink():
        raise PhaseGateConfigError(f"phase gate path must not be a symlink: {path}")


def ensure_gate_layout(config: PhaseGateConfig) -> None:
    _reject_symlink(config.root_dir)
    config.root_dir.mkdir(parents=True, exist_ok=True)
    _reject_symlink(config.root_dir)
    scope_dir = config.root_dir / config.scope
    _reject_symlink(scope_dir)
    scope_dir.mkdir(mode=0o755, parents=False, exist_ok=True)
    _reject_symlink(scope_dir)
    if not os.access(scope_dir, os.W_OK | os.X_OK):
        raise PhaseGateConfigError(f"phase gate directory is not writable: {scope_dir}")
    config.event_log.parent.mkdir(parents=True, exist_ok=True)


def _slot_path(config: PhaseGateConfig, slot_index: int) -> Path:
    return config.root_dir / config.scope / f"slot-{slot_index:04d}.lock"


def append_gate_event(event: Mapping[str, Any], event_log: Path) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **event,
    }
    payload = (json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n").encode()
    fd = -1
    try:
        fd = os.open(
            event_log,
            os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC,
            0o644,
        )
        os.write(fd, payload)
    except OSError as exc:
        print(f"phase gate event log warning: {exc}", file=os.sys.stderr)
    finally:
        if fd >= 0:
            os.close(fd)


def _ordered_slot_indices(config: PhaseGateConfig, owner_id: str) -> list[int]:
    if config.limit <= 0:
        return []
    start = hash(owner_id) % config.limit
    return [(start + offset) % config.limit for offset in range(config.limit)]


def try_acquire_slot(
    config: PhaseGateConfig,
    owner_id: str,
    *,
    wait_s: float = 0.0,
) -> PhaseLease | None:
    for slot_index in _ordered_slot_indices(config, owner_id):
        path = _slot_path(config, slot_index)
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            continue
        except BaseException:
            os.close(fd)
            raise

        acquired_monotonic = time.monotonic()
        holder = {
            "owner_id": owner_id,
            "scope": config.scope,
            "slot": slot_index,
            "pid": os.getpid(),
            "acquired_at": datetime.now(timezone.utc).isoformat(),
            "acquired_monotonic": acquired_monotonic,
        }
        try:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, json.dumps(holder, ensure_ascii=True, sort_keys=True).encode())
            os.fsync(fd)
        except BaseException:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
            raise
        return PhaseLease(
            scope=config.scope,
            slot_index=slot_index,
            owner_id=owner_id,
            fd=fd,
            event_log=config.event_log,
            acquired_monotonic=acquired_monotonic,
            wait_s=wait_s,
        )
    return None


async def acquire_phase_lease(
    config: PhaseGateConfig,
    owner_id: str,
) -> PhaseLease | NullPhaseLease:
    if config.limit == 0:
        return NullPhaseLease(scope=config.scope, owner_id=owner_id)

    ensure_gate_layout(config)
    started = time.monotonic()
    append_gate_event(
        {
            "event": "wait_start",
            "scope": config.scope,
            "owner_id": owner_id,
            "limit": config.limit,
            "pid": os.getpid(),
        },
        config.event_log,
    )
    while True:
        wait_s = time.monotonic() - started
        lease = try_acquire_slot(config, owner_id, wait_s=wait_s)
        if lease is not None:
            append_gate_event(
                {
                    "event": "acquired",
                    "scope": config.scope,
                    "owner_id": owner_id,
                    "slot": lease.slot_index,
                    "wait_s": round(wait_s, 6),
                    "pid": os.getpid(),
                },
                config.event_log,
            )
            return lease
        if wait_s >= config.wait_timeout_s:
            append_gate_event(
                {
                    "event": "timeout",
                    "scope": config.scope,
                    "owner_id": owner_id,
                    "limit": config.limit,
                    "wait_s": round(wait_s, 6),
                    "pid": os.getpid(),
                },
                config.event_log,
            )
            raise PhaseGateTimeout(
                f"phase gate timeout: scope={config.scope} limit={config.limit} "
                f"owner={owner_id} waited={wait_s:.3f}s"
            )
        await asyncio.sleep(min(config.poll_interval_s, config.wait_timeout_s - wait_s))


def release_phase_lease(lease: PhaseLease | NullPhaseLease) -> None:
    if lease.released:
        return
    lease.released = True
    if isinstance(lease, NullPhaseLease):
        return

    hold_s = max(0.0, time.monotonic() - lease.acquired_monotonic)
    try:
        append_gate_event(
            {
                "event": "released",
                "scope": lease.scope,
                "owner_id": lease.owner_id,
                "slot": lease.slot_index,
                "wait_s": round(lease.wait_s, 6),
                "hold_s": round(hold_s, 6),
                "pid": os.getpid(),
            },
            lease.event_log,
        )
    finally:
        try:
            fcntl.flock(lease.fd, fcntl.LOCK_UN)
        finally:
            os.close(lease.fd)


@asynccontextmanager
async def phase_gate(
    scope: str,
    rollout_id: str | None = None,
) -> AsyncIterator[PhaseLease | NullPhaseLease]:
    config = load_phase_gate_config(scope)
    owner_id = make_owner_id(scope, rollout_id)
    lease: PhaseLease | NullPhaseLease | None = None
    try:
        lease = await acquire_phase_lease(config, owner_id)
        yield lease
    except BaseException as exc:
        if lease is not None and not isinstance(exc, (KeyboardInterrupt, SystemExit)):
            append_gate_event(
                {
                    "event": "error",
                    "scope": scope,
                    "owner_id": owner_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:500],
                    "pid": os.getpid(),
                },
                config.event_log,
            )
        raise
    finally:
        if lease is not None:
            release_phase_lease(lease)


def snapshot_phase_gate(scope: str) -> dict[str, Any]:
    config = load_phase_gate_config(scope)
    if config.limit == 0:
        return {"scope": scope, "limit": 0, "occupied": 0, "free": 0, "slots": []}
    ensure_gate_layout(config)
    slots: list[dict[str, Any]] = []
    occupied = 0
    for slot_index in range(config.limit):
        path = _slot_path(config, slot_index)
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
        holder: dict[str, Any] | None = None
        is_occupied = False
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                is_occupied = True
                occupied += 1
                os.lseek(fd, 0, os.SEEK_SET)
                raw = os.read(fd, 8192).decode(errors="replace")
                try:
                    parsed = json.loads(raw) if raw else {}
                    holder = parsed if isinstance(parsed, dict) else {"raw": raw[:500]}
                except json.JSONDecodeError:
                    holder = {"raw": raw[:500]}
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        slots.append(
            {
                "slot": slot_index,
                "occupied": is_occupied,
                "holder": holder,
            }
        )
    return {
        "scope": scope,
        "limit": config.limit,
        "occupied": occupied,
        "free": config.limit - occupied,
        "slots": slots,
    }


def validate_phase_gate_runtime_config(
    gate_config: PhaseGateConfig,
    *,
    agent_setup_timeout_s: float,
    tool_install_exec_timeout_s: float,
    tool_install_budget_s: float,
    setup_margin_s: float = 120.0,
) -> None:
    if tool_install_exec_timeout_s < 30:
        raise PhaseGateConfigError("tool install exec timeout must be >= 30 seconds")
    if tool_install_budget_s < tool_install_exec_timeout_s:
        raise PhaseGateConfigError(
            "tool install budget must be >= tool install exec timeout"
        )
    minimum_setup_timeout = (
        gate_config.wait_timeout_s + tool_install_budget_s + setup_margin_s
    )
    if gate_config.limit > 0 and agent_setup_timeout_s < minimum_setup_timeout:
        raise PhaseGateConfigError(
            "agent setup timeout is too small: "
            f"configured={agent_setup_timeout_s:g}s "
            f"required>={minimum_setup_timeout:g}s"
        )
    ensure_gate_layout(gate_config)
