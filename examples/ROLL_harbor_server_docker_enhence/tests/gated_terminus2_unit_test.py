"""Behavior checks for GatedTerminus2 without starting Docker."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import roll_harbor_phase_gate.gated_terminus2 as module  # noqa: E402
from roll_harbor_phase_gate.file_semaphore import snapshot_phase_gate  # noqa: E402


class FakeSession:
    fail = False

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    async def start(self) -> None:
        if self.fail:
            raise RuntimeError("fake setup failure")


def fake_agent():
    agent = object.__new__(module.GatedTerminus2)
    agent._record_terminal_session = True
    agent._tmux_pane_width = 160
    agent._tmux_pane_height = 40
    agent._extra_env = {"A": "B"}
    return agent


def fake_environment(root: Path):
    return SimpleNamespace(
        trial_paths=SimpleNamespace(agent_dir=root / "agent"),
        default_user="root",
    )


def main() -> None:
    old_env = os.environ.copy()
    original_session = module.ConfigurableTmuxSession
    with tempfile.TemporaryDirectory(prefix="gated-terminus2-") as td:
        root = Path(td)
        try:
            os.environ.update(
                {
                    "ROLL_ID": "unit-rollout",
                    "ROLL_HARBOR_AGENT_SETUP_MAX_CONCURRENT": "1",
                    "ROLL_HARBOR_AGENT_SETUP_GATE_WAIT_TIMEOUT_S": "1",
                    "ROLL_HARBOR_PHASE_GATE_POLL_INTERVAL_S": "0.01",
                    "ROLL_HARBOR_PHASE_GATE_ROOT": str(root / "locks"),
                    "ROLL_HARBOR_PHASE_GATE_EVENT_LOG": str(root / "events.jsonl"),
                }
            )
            module.ConfigurableTmuxSession = FakeSession
            agent = fake_agent()
            assert agent.name() == "terminus-2"
            asyncio.run(agent.setup(fake_environment(root)))
            assert isinstance(agent._session, FakeSession)
            assert snapshot_phase_gate("agent_setup")["occupied"] == 0

            FakeSession.fail = True
            try:
                asyncio.run(fake_agent().setup(fake_environment(root)))
            except RuntimeError as exc:
                assert "fake setup failure" in str(exc)
            else:
                raise AssertionError("fake setup failure was swallowed")
            assert snapshot_phase_gate("agent_setup")["occupied"] == 0
        finally:
            FakeSession.fail = False
            module.ConfigurableTmuxSession = original_session
            os.environ.clear()
            os.environ.update(old_env)
    print("ok")


if __name__ == "__main__":
    main()

