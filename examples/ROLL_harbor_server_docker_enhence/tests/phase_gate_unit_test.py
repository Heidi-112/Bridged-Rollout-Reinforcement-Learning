"""Unit checks for the file-backed phase gate."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roll_harbor_phase_gate.file_semaphore import (  # noqa: E402
    PhaseGateConfigError,
    acquire_phase_lease,
    load_phase_gate_config,
    release_phase_lease,
    snapshot_phase_gate,
    validate_phase_gate_runtime_config,
)


def main() -> None:
    old_env = os.environ.copy()
    with tempfile.TemporaryDirectory(prefix="phase-gate-unit-") as td:
        root = Path(td)
        try:
            os.environ.update(
                {
                    "ROLL_HARBOR_AGENT_SETUP_MAX_CONCURRENT": "2",
                    "ROLL_HARBOR_AGENT_SETUP_GATE_WAIT_TIMEOUT_S": "1",
                    "ROLL_HARBOR_PHASE_GATE_POLL_INTERVAL_S": "0.01",
                    "ROLL_HARBOR_PHASE_GATE_ROOT": str(root / "locks"),
                    "ROLL_HARBOR_PHASE_GATE_EVENT_LOG": str(root / "events.jsonl"),
                }
            )
            config = load_phase_gate_config("agent_setup")
            validate_phase_gate_runtime_config(
                config,
                agent_setup_timeout_s=151,
                tool_install_exec_timeout_s=30,
                tool_install_budget_s=30,
            )
            lease = asyncio.run(acquire_phase_lease(config, "unit-owner"))
            snapshot = snapshot_phase_gate("agent_setup")
            assert snapshot["occupied"] == 1, snapshot
            release_phase_lease(lease)
            release_phase_lease(lease)
            snapshot = snapshot_phase_gate("agent_setup")
            assert snapshot["occupied"] == 0, snapshot
            events = (root / "events.jsonl").read_text()
            assert '"event": "acquired"' in events
            assert '"event": "released"' in events

            try:
                validate_phase_gate_runtime_config(
                    config,
                    agent_setup_timeout_s=150,
                    tool_install_exec_timeout_s=30,
                    tool_install_budget_s=30,
                )
            except PhaseGateConfigError:
                pass
            else:
                raise AssertionError("undersized setup timeout was accepted")

            os.environ["ROLL_HARBOR_AGENT_SETUP_MAX_CONCURRENT"] = "0"
            disabled = load_phase_gate_config("agent_setup")
            lease = asyncio.run(acquire_phase_lease(disabled, "disabled-owner"))
            release_phase_lease(lease)
        finally:
            os.environ.clear()
            os.environ.update(old_env)
    print("ok")


if __name__ == "__main__":
    main()

