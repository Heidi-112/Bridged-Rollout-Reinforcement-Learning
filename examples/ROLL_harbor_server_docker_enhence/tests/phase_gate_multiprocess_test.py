"""Cross-process cap and crash recovery checks for the phase gate."""

from __future__ import annotations

import asyncio
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roll_harbor_phase_gate.file_semaphore import (  # noqa: E402
    PhaseGateConfig,
    acquire_phase_lease,
    release_phase_lease,
    try_acquire_slot,
)


def worker(
    config: PhaseGateConfig,
    index: int,
    active: mp.Value,
    maximum: mp.Value,
) -> None:
    lease = asyncio.run(acquire_phase_lease(config, f"worker-{index}"))
    try:
        with active.get_lock():
            active.value += 1
            current = active.value
        with maximum.get_lock():
            maximum.value = max(maximum.value, current)
        time.sleep(0.03 + (index % 5) * 0.005)
    finally:
        with active.get_lock():
            active.value -= 1
        release_phase_lease(lease)


def crash_holder(config: PhaseGateConfig, ready: mp.Event) -> None:
    lease = asyncio.run(acquire_phase_lease(config, "crash-holder"))
    ready.set()
    time.sleep(60)
    release_phase_lease(lease)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="phase-gate-mp-") as td:
        root = Path(td)
        config = PhaseGateConfig(
            scope="agent_setup",
            limit=8,
            wait_timeout_s=10,
            poll_interval_s=0.005,
            root_dir=root / "locks",
            event_log=root / "events.jsonl",
        )
        active = mp.Value("i", 0)
        maximum = mp.Value("i", 0)
        processes = [
            mp.Process(target=worker, args=(config, i, active, maximum))
            for i in range(32)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(15)
            assert process.exitcode == 0, (process.pid, process.exitcode)
        assert 1 < maximum.value <= config.limit, maximum.value
        assert active.value == 0, active.value

        crash_config = PhaseGateConfig(
            scope="agent_setup",
            limit=1,
            wait_timeout_s=2,
            poll_interval_s=0.01,
            root_dir=root / "crash-locks",
            event_log=root / "crash-events.jsonl",
        )
        ready = mp.Event()
        process = mp.Process(target=crash_holder, args=(crash_config, ready))
        process.start()
        assert ready.wait(5), "crash holder did not acquire a slot"
        assert try_acquire_slot(crash_config, "blocked") is None
        process.terminate()
        process.join(5)
        assert process.exitcode is not None
        recovered = None
        deadline = time.monotonic() + 2
        while recovered is None and time.monotonic() < deadline:
            recovered = try_acquire_slot(crash_config, "recovered")
            if recovered is None:
                time.sleep(0.01)
        assert recovered is not None, "slot remained locked after process death"
        release_phase_lease(recovered)
    print(f"ok max_observed={maximum.value}")


if __name__ == "__main__":
    main()

