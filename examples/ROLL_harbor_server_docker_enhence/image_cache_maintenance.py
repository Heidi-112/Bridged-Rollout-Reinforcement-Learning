"""Single-instance background maintenance for the ROLL Harbor image cache."""

from __future__ import annotations

import contextlib
import fcntl
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from image_cache_runner import (
    append_event,
    docker_root_free_bytes,
    maybe_prune,
    maybe_prune_docker_cache,
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@contextlib.contextmanager
def try_file_lock(path: Path) -> Iterator[bool]:
    """Try a host-wide lock without queueing a second maintenance pass."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class ImageCacheMaintenanceWorker:
    def __init__(
        self,
        *,
        meta_dir: Path,
        min_free: int,
        target_free: int,
        max_bytes: int,
        min_interval_s: float,
        periodic_interval_s: float,
        max_candidates: int,
        max_wall_time_s: float,
        enabled: bool,
    ) -> None:
        if min_free < 0 or target_free < min_free or max_bytes < 0:
            raise ValueError("image cache byte limits must satisfy 0 <= min_free <= target_free and max_bytes >= 0")
        if min_interval_s < 0 or periodic_interval_s <= 0:
            raise ValueError("maintenance intervals must satisfy min_interval_s >= 0 and periodic_interval_s > 0")
        if max_candidates < 0 or max_wall_time_s < 0:
            raise ValueError("maintenance work limits must be non-negative")

        self.meta_dir = meta_dir
        self.min_free = min_free
        self.target_free = target_free
        self.max_bytes = max_bytes
        self.min_interval_s = min_interval_s
        self.periodic_interval_s = periodic_interval_s
        self.max_candidates = max_candidates
        self.max_wall_time_s = max_wall_time_s
        self.enabled = enabled

        self._pending = threading.Event()
        self._stop = threading.Event()
        self._state_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._last_run_mono = 0.0
        self._state: dict[str, Any] = {
            "running": False,
            "last_started": None,
            "last_finished": None,
            "last_duration_s": None,
            "last_error": None,
            "last_pruned_count": 0,
            "last_cache_action_count": 0,
            "last_trigger_rollout_id": None,
            "request_count": 0,
            "run_count": 0,
            "lock_skipped_count": 0,
        }

    @classmethod
    def from_env(cls) -> "ImageCacheMaintenanceWorker":
        min_free = int(os.getenv("HARBOR_IMAGE_CACHE_MIN_FREE_BYTES", "0"))
        target_free = int(os.getenv("HARBOR_IMAGE_CACHE_TARGET_FREE_BYTES", str(min_free)))
        return cls(
            meta_dir=Path(os.getenv("HARBOR_IMAGE_CACHE_META", "/var/lib/roll-harbor-image-cache")),
            min_free=min_free,
            target_free=target_free,
            max_bytes=int(os.getenv("HARBOR_IMAGE_CACHE_MAX_BYTES", "0")),
            min_interval_s=float(os.getenv("ROLL_IMAGE_CACHE_MAINTENANCE_MIN_INTERVAL_S", "60")),
            periodic_interval_s=float(os.getenv("ROLL_IMAGE_CACHE_MAINTENANCE_PERIODIC_INTERVAL_S", "300")),
            max_candidates=int(os.getenv("ROLL_IMAGE_CACHE_MAINTENANCE_MAX_CANDIDATES", "100")),
            max_wall_time_s=float(os.getenv("ROLL_IMAGE_CACHE_MAINTENANCE_MAX_WALL_TIME_S", "30")),
            enabled=_env_bool("ROLL_IMAGE_CACHE_MAINTENANCE_ENABLED", False),
        )

    def start(self) -> None:
        if not self.enabled or (self._thread is not None and self._thread.is_alive()):
            return
        self._thread = threading.Thread(target=self._run_loop, name="image-cache-maintenance", daemon=True)
        self._thread.start()

    def request(self, rollout_id: str) -> None:
        if not self.enabled:
            return
        with self._state_lock:
            self._state["last_trigger_rollout_id"] = rollout_id
            self._state["request_count"] += 1
        self._pending.set()

    def snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            state = dict(self._state)
        return {"enabled": self.enabled, "pending": self._pending.is_set(), **state}

    def stop(self, timeout_s: float) -> None:
        self._stop.set()
        self._pending.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(0.0, timeout_s))

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            self._pending.wait(timeout=self.periodic_interval_s)
            if self._stop.is_set():
                return

            delay = max(0.0, self.min_interval_s - (time.monotonic() - self._last_run_mono))
            if self._stop.wait(delay):
                return
            self._pending.clear()
            self._execute_once()
            self._last_run_mono = time.monotonic()

    def _execute_once(self) -> None:
        started_wall = time.time()
        started_mono = time.monotonic()
        with self._state_lock:
            self._state.update({"running": True, "last_started": started_wall, "last_error": None})
        try:
            result = self._run_once()
            with self._state_lock:
                self._state["last_pruned_count"] = int(result.get("pruned_count", 0))
                self._state["last_cache_action_count"] = int(result.get("cache_action_count", 0))
                if result.get("lock_skipped"):
                    self._state["lock_skipped_count"] += 1
        except Exception as exc:
            with self._state_lock:
                self._state["last_error"] = f"{type(exc).__name__}: {exc}"
            self._append_event_best_effort(
                {"event": "maintenance_failed", "error": f"{type(exc).__name__}: {exc}"}
            )
        finally:
            finished = time.time()
            with self._state_lock:
                self._state.update(
                    {
                        "running": False,
                        "last_finished": finished,
                        "last_duration_s": time.monotonic() - started_mono,
                        "run_count": self._state["run_count"] + 1,
                    }
                )

    def _run_once(self) -> dict[str, Any]:
        lock_path = self.meta_dir / "maintenance.lock"
        with try_file_lock(lock_path) as acquired:
            if not acquired:
                return {"lock_skipped": True, "pruned_count": 0, "cache_action_count": 0}

            free_before = docker_root_free_bytes()
            disk_pressure = self.min_free > 0 and free_before < self.min_free
            pruned = maybe_prune(
                self.meta_dir,
                min_free=self.min_free,
                target_free=self.target_free,
                max_bytes=self.max_bytes,
                max_candidates=self.max_candidates,
                max_wall_time_s=self.max_wall_time_s,
            )
            free_after_images = docker_root_free_bytes()
            cache_actions: list[dict[str, Any]] = []
            if disk_pressure and free_after_images < self.target_free:
                cache_actions = maybe_prune_docker_cache(min_free=self.target_free, meta_dir=self.meta_dir)
            free_after = docker_root_free_bytes()
            result = {
                "lock_skipped": False,
                "free_before": free_before,
                "free_after": free_after,
                "pruned_count": len(pruned),
                "cache_action_count": len(cache_actions),
            }
            self._append_event_best_effort({"event": "maintenance_finished", **result})
            return result

    def _append_event_best_effort(self, event: dict[str, Any]) -> None:
        try:
            append_event(self.meta_dir, event)
        except Exception:
            # Maintenance observability must not be able to kill the worker.
            pass


__all__ = ["ImageCacheMaintenanceWorker", "try_file_lock"]
