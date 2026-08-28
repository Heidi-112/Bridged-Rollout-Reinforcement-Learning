"""Bounded cleanup for Docker Compose resources owned by one Harbor rollout."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


CommandRunner = Callable[[list[str], float], subprocess.CompletedProcess[str]]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"", "0", "false", "no", "off"}


def compose_project_name(rollout_id: str) -> str:
    """Mirror Harbor's Docker Compose project-name sanitization."""
    name = f"{rollout_id}__env".lower()
    if not re.match(r"^[a-z0-9]", name):
        name = "0" + name
    return re.sub(r"[^a-z0-9_-]", "-", name)


def _default_command_runner(args: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        check=False,
        capture_output=True,
        text=True,
        timeout=max(0.1, timeout_s),
    )


def _process_start_ticks(pid: int) -> str | None:
    try:
        # Field 22 follows the parenthesized comm field in /proc/<pid>/stat.
        suffix = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return suffix[19]
    except (IndexError, OSError):
        return None


@dataclass(frozen=True)
class CleanupConfig:
    enabled: bool
    max_concurrent: int
    gate_wait_timeout_s: float
    total_timeout_s: float
    command_timeout_s: float
    retries: int
    ownership_dir: Path

    @classmethod
    def from_env(cls) -> "CleanupConfig":
        default_ownership_dir = Path(__file__).resolve().parent / "state" / "project_ownership"
        return cls(
            enabled=_env_bool("ROLL_HARBOR_PROJECT_CLEANUP_ENABLED", True),
            max_concurrent=max(1, int(os.getenv("ROLL_HARBOR_PROJECT_CLEANUP_MAX_CONCURRENT", "4"))),
            gate_wait_timeout_s=max(
                0.1, float(os.getenv("ROLL_HARBOR_PROJECT_CLEANUP_GATE_WAIT_TIMEOUT_S", "120"))
            ),
            total_timeout_s=max(1.0, float(os.getenv("ROLL_HARBOR_PROJECT_CLEANUP_TIMEOUT_S", "60"))),
            command_timeout_s=max(
                0.1, float(os.getenv("ROLL_HARBOR_PROJECT_CLEANUP_COMMAND_TIMEOUT_S", "20"))
            ),
            retries=max(1, int(os.getenv("ROLL_HARBOR_PROJECT_CLEANUP_RETRIES", "2"))),
            ownership_dir=Path(
                os.getenv(
                    "ROLL_HARBOR_PROJECT_OWNERSHIP_DIR",
                    str(default_ownership_dir),
                )
            ),
        )


class ProjectCleanupManager:
    def __init__(
        self,
        config: CleanupConfig,
        *,
        command_runner: CommandRunner | None = None,
    ) -> None:
        self.config = config
        self._run_command = command_runner or _default_command_runner
        self._gate = threading.BoundedSemaphore(config.max_concurrent)
        self._stats_lock = threading.Lock()
        self._journal_lock = threading.Lock()
        self._stats: dict[str, Any] = {
            "request_count": 0,
            "success_count": 0,
            "failure_count": 0,
            "gate_timeout_count": 0,
            "reconcile_running": False,
            "last_result": None,
        }
        if config.enabled:
            config.ownership_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "ProjectCleanupManager":
        return cls(CleanupConfig.from_env())

    def claim(self, rollout_id: str) -> None:
        if not self.config.enabled:
            return
        record = {
            "rollout_id": rollout_id,
            "project": compose_project_name(rollout_id),
            "owner_pid": os.getpid(),
            "owner_start_ticks": _process_start_ticks(os.getpid()),
            "claimed_at": time.time(),
        }
        path = self._record_path(rollout_id)
        tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
        with self._journal_lock:
            tmp.write_text(json.dumps(record, ensure_ascii=True, sort_keys=True))
            os.replace(tmp, path)

    def release_claim(self, rollout_id: str) -> None:
        if not self.config.enabled:
            return
        with self._journal_lock:
            self._record_path(rollout_id).unlink(missing_ok=True)

    def cleanup(self, rollout_id: str, *, reason: str) -> dict[str, Any]:
        project = compose_project_name(rollout_id)
        started = time.monotonic()
        with self._stats_lock:
            self._stats["request_count"] += 1

        if not self.config.enabled:
            return {
                "ok": True,
                "enabled": False,
                "rollout_id": rollout_id,
                "project": project,
                "reason": reason,
                "skipped": "disabled",
                "elapsed_s": 0.0,
            }

        if not self._gate.acquire(timeout=self.config.gate_wait_timeout_s):
            result = {
                "ok": False,
                "enabled": True,
                "rollout_id": rollout_id,
                "project": project,
                "reason": reason,
                "error": "cleanup_gate_timeout",
                "elapsed_s": round(time.monotonic() - started, 3),
            }
            self._record_result(result, gate_timeout=True)
            return result

        try:
            result = self._cleanup_under_gate(rollout_id, project, reason, started)
        finally:
            self._gate.release()

        if result["ok"]:
            self.release_claim(rollout_id)
        self._record_result(result)
        return result

    def start_reconciliation(self, logger: Callable[..., None]) -> threading.Thread | None:
        if not self.config.enabled:
            return None
        thread = threading.Thread(
            target=self._reconcile_stale,
            args=(logger,),
            name="roll-harbor-project-reconcile",
            daemon=True,
        )
        thread.start()
        return thread

    def snapshot(self) -> dict[str, Any]:
        with self._stats_lock:
            data = dict(self._stats)
        try:
            data["ownership_record_count"] = len(list(self.config.ownership_dir.glob("*.json")))
        except OSError:
            data["ownership_record_count"] = None
        data.update(
            {
                "enabled": self.config.enabled,
                "max_concurrent": self.config.max_concurrent,
                "gate_wait_timeout_s": self.config.gate_wait_timeout_s,
                "total_timeout_s": self.config.total_timeout_s,
                "command_timeout_s": self.config.command_timeout_s,
                "retries": self.config.retries,
                "ownership_dir": str(self.config.ownership_dir),
            }
        )
        return data

    def _cleanup_under_gate(
        self,
        rollout_id: str,
        project: str,
        reason: str,
        started: float,
    ) -> dict[str, Any]:
        deadline = started + self.config.total_timeout_s
        errors: list[str] = []
        actions: list[dict[str, Any]] = []
        before: dict[str, list[str]] = {}
        after: dict[str, list[str]] = {}
        attempts = 0

        try:
            before = self._inventory(project, deadline)
            after = before
            for attempts in range(1, self.config.retries + 1):
                if not any(after.values()):
                    break
                self._remove_inventory(after, deadline, errors, actions)
                after = self._inventory(project, deadline)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

        ok = bool(before) and not any(after.values())
        return {
            "ok": ok,
            "enabled": True,
            "rollout_id": rollout_id,
            "project": project,
            "reason": reason,
            "attempts": attempts,
            "before": before,
            "after": after,
            "actions": actions,
            "errors": errors,
            "elapsed_s": round(time.monotonic() - started, 3),
        }

    def _inventory(self, project: str, deadline: float) -> dict[str, list[str]]:
        label = f"label=com.docker.compose.project={project}"
        commands = {
            "containers": ["docker", "ps", "-aq", "--filter", label],
            "networks": ["docker", "network", "ls", "-q", "--filter", label],
            "volumes": ["docker", "volume", "ls", "-q", "--filter", label],
        }
        inventory: dict[str, list[str]] = {}
        for kind, command in commands.items():
            result = self._run(command, deadline)
            if result.returncode != 0:
                raise RuntimeError(f"{' '.join(command[:3])} failed: {result.stderr.strip()[:300]}")
            inventory[kind] = [line for line in result.stdout.splitlines() if line]
        return inventory

    def _remove_inventory(
        self,
        inventory: dict[str, list[str]],
        deadline: float,
        errors: list[str],
        actions: list[dict[str, Any]],
    ) -> None:
        commands = [
            (["docker", "rm", "-f"], inventory.get("containers", [])),
            (["docker", "volume", "rm", "-f"], inventory.get("volumes", [])),
            (["docker", "network", "rm"], inventory.get("networks", [])),
        ]
        for prefix, resource_ids in commands:
            if not resource_ids:
                continue
            result = self._run([*prefix, *resource_ids], deadline)
            actions.append(
                {
                    "operation": " ".join(prefix),
                    "resource_ids": resource_ids,
                    "returncode": result.returncode,
                    "stderr": result.stderr.strip()[:300],
                }
            )
            if result.returncode != 0:
                errors.append(f"{' '.join(prefix)} failed: {result.stderr.strip()[:300]}")

    def _run(self, command: list[str], deadline: float) -> subprocess.CompletedProcess[str]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, self.config.total_timeout_s)
        return self._run_command(command, min(self.config.command_timeout_s, remaining))

    def _reconcile_stale(self, logger: Callable[..., None]) -> None:
        with self._stats_lock:
            self._stats["reconcile_running"] = True
        try:
            for path in sorted(self.config.ownership_dir.glob("*.json")):
                try:
                    record = json.loads(path.read_text())
                    rollout_id = str(record["rollout_id"])
                    owner_pid = int(record.get("owner_pid") or 0)
                    owner_ticks = record.get("owner_start_ticks")
                except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    logger("project_reconcile_bad_record", path=str(path), error=str(exc)[:300])
                    continue
                if owner_pid > 0 and owner_ticks and _process_start_ticks(owner_pid) == owner_ticks:
                    logger("project_reconcile_owner_alive", rollout_id=rollout_id, owner_pid=owner_pid)
                    continue
                result = self.cleanup(rollout_id, reason="server_restart_reconcile")
                logger("project_reconcile_result", **self.log_fields(result))
        finally:
            with self._stats_lock:
                self._stats["reconcile_running"] = False

    def _record_path(self, rollout_id: str) -> Path:
        digest = hashlib.sha256(rollout_id.encode("utf-8")).hexdigest()
        return self.config.ownership_dir / f"{digest}.json"

    def _record_result(self, result: dict[str, Any], *, gate_timeout: bool = False) -> None:
        with self._stats_lock:
            if result["ok"]:
                self._stats["success_count"] += 1
            else:
                self._stats["failure_count"] += 1
            if gate_timeout:
                self._stats["gate_timeout_count"] += 1
            self._stats["last_result"] = self.log_fields(result)

    @staticmethod
    def log_fields(result: dict[str, Any]) -> dict[str, Any]:
        before = result.get("before") or {}
        after = result.get("after") or {}
        return {
            "rollout_id": result.get("rollout_id"),
            "project": result.get("project"),
            "reason": result.get("reason"),
            "ok": result.get("ok"),
            "elapsed_s": result.get("elapsed_s"),
            "before_counts": {key: len(value) for key, value in before.items()},
            "after_counts": {key: len(value) for key, value in after.items()},
            "actions": [
                {
                    "operation": action.get("operation"),
                    "resource_ids": action.get("resource_ids"),
                    "returncode": action.get("returncode"),
                }
                for action in result.get("actions") or []
            ],
            "remaining": after,
            "errors": result.get("errors") or ([result["error"]] if result.get("error") else []),
        }
