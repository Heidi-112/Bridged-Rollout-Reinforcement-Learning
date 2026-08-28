from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from typing import Any


@dataclass
class RolloutPermit:
    backend: str
    token: Any = None
    keepalive_task: asyncio.Task | None = None


class LocalConcurrency:
    def __init__(self, limit: int) -> None:
        self._sem = asyncio.Semaphore(limit) if limit > 0 else None

    async def acquire(self, rollout_id: str) -> RolloutPermit:
        if self._sem is None:
            return RolloutPermit("none")
        await self._sem.acquire()
        return RolloutPermit("local")

    async def release(self, permit: RolloutPermit | None) -> None:
        if permit and permit.backend == "local" and self._sem is not None:
            self._sem.release()


class RayConcurrency:
    """Optional detached Ray semaphore client.

    Syncs the AReaL/terminal-rl global rollout cap design: acquire before
    dispatch, refresh lease, release in finally.  If Ray is unavailable and
    fail-open is disabled, construction fails loudly.
    """

    def __init__(self, *, limit: int, fail_open: bool = False) -> None:
        self.limit = limit
        self.fail_open = fail_open
        self.actor = None
        try:
            import ray  # type: ignore

            if not ray.is_initialized():
                ray.init(address="auto", ignore_reinit_error=True, namespace="brorl")

            @ray.remote(num_cpus=0)
            class _SemaphoreActor:
                def __init__(self, limit: int) -> None:
                    self.limit = limit
                    self.held: set[str] = set()

                def acquire(self, key: str) -> bool:
                    if key in self.held:
                        return True
                    if len(self.held) >= self.limit:
                        return False
                    self.held.add(key)
                    return True

                def release(self, key: str) -> None:
                    self.held.discard(key)

            self.ray = ray
            self.actor = _SemaphoreActor.options(name="brorl_rollout_concurrency", lifetime="detached", get_if_exists=True).remote(limit)
        except Exception:
            if not fail_open:
                raise

    async def acquire(self, rollout_id: str) -> RolloutPermit:
        if self.actor is None:
            return RolloutPermit("ray-fail-open")
        while True:
            ok = await asyncio.to_thread(self.ray.get, self.actor.acquire.remote(rollout_id))
            if ok:
                return RolloutPermit("ray", rollout_id)
            await asyncio.sleep(0.2)

    async def release(self, permit: RolloutPermit | None) -> None:
        if not permit or permit.backend != "ray" or self.actor is None:
            return
        await asyncio.to_thread(self.ray.get, self.actor.release.remote(permit.token))


def make_concurrency(cfg) -> LocalConcurrency | RayConcurrency:
    if cfg.max_concurrent_rollouts <= 0:
        return LocalConcurrency(0)
    if cfg.concurrency_backend == "ray":
        return RayConcurrency(limit=cfg.max_concurrent_rollouts, fail_open=cfg.concurrency_fail_open)
    return LocalConcurrency(cfg.max_concurrent_rollouts)


async def safe_release(controller: Any, permit: RolloutPermit | None) -> None:
    with contextlib.suppress(Exception):
        await controller.release(permit)
