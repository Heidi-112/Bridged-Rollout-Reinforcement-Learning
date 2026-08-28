"""Unit tests for exact-label, bounded Harbor Compose cleanup."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from project_cleanup import CleanupConfig, ProjectCleanupManager, compose_project_name


class FakeDocker:
    def __init__(self, *, with_resources: bool = True) -> None:
        self.resources = {
            "containers": ["container-1"] if with_resources else [],
            "networks": ["network-1"] if with_resources else [],
            "volumes": ["volume-1"] if with_resources else [],
        }
        self.commands: list[list[str]] = []

    def __call__(self, args: list[str], _timeout_s: float) -> subprocess.CompletedProcess[str]:
        self.commands.append(args)
        if args[:3] == ["docker", "ps", "-aq"]:
            return self._result(args, self.resources["containers"])
        if args[:4] == ["docker", "network", "ls", "-q"]:
            return self._result(args, self.resources["networks"])
        if args[:4] == ["docker", "volume", "ls", "-q"]:
            return self._result(args, self.resources["volumes"])
        if args[:3] == ["docker", "rm", "-f"]:
            self.resources["containers"] = []
            return self._result(args, [])
        if args[:4] == ["docker", "volume", "rm", "-f"]:
            self.resources["volumes"] = []
            return self._result(args, [])
        if args[:3] == ["docker", "network", "rm"]:
            self.resources["networks"] = []
            return self._result(args, [])
        raise AssertionError(f"unexpected command: {args}")

    @staticmethod
    def _result(args: list[str], values: list[str]) -> subprocess.CompletedProcess[str]:
        output = "".join(f"{value}\n" for value in values)
        return subprocess.CompletedProcess(args, 0, stdout=output, stderr="")


def config(root: Path) -> CleanupConfig:
    return CleanupConfig(
        enabled=True,
        max_concurrent=2,
        gate_wait_timeout_s=1.0,
        total_timeout_s=5.0,
        command_timeout_s=1.0,
        retries=2,
        ownership_dir=root,
    )


def test_cleanup_uses_exact_project_label_and_releases_claim(tmp: Path) -> None:
    fake = FakeDocker()
    manager = ProjectCleanupManager(config(tmp), command_runner=fake)
    rollout_id = "TB2.Task/ABC"
    project = compose_project_name(rollout_id)
    assert project == "tb2-task-abc__env"
    manager.claim(rollout_id)
    assert len(list(tmp.glob("*.json"))) == 1

    result = manager.cleanup(rollout_id, reason="unit")
    assert result["ok"] is True
    assert not any(result["after"].values())
    assert len(list(tmp.glob("*.json"))) == 0
    label = f"label=com.docker.compose.project={project}"
    assert all(label in command for command in fake.commands if "--filter" in command)
    assert not any(command[:2] == ["docker", "system"] for command in fake.commands)
    assert not any(command[:2] == ["docker", "image"] for command in fake.commands)


def test_empty_cleanup_is_success(tmp: Path) -> None:
    manager = ProjectCleanupManager(config(tmp), command_runner=FakeDocker(with_resources=False))
    manager.claim("empty")
    result = manager.cleanup("empty", reason="normal_completed")
    assert result["ok"] is True
    assert result["attempts"] == 1


def test_reconcile_skips_live_owner_and_cleans_stale(tmp: Path) -> None:
    fake = FakeDocker(with_resources=False)
    manager = ProjectCleanupManager(config(tmp), command_runner=fake)
    manager.claim("live")
    stale_path = manager._record_path("stale")
    stale_path.write_text(
        json.dumps(
            {
                "rollout_id": "stale",
                "project": "stale__env",
                "owner_pid": 99999999,
                "owner_start_ticks": "1",
            }
        )
    )
    events: list[tuple[str, dict]] = []
    thread = manager.start_reconciliation(lambda event, **fields: events.append((event, fields)))
    assert thread is not None
    thread.join(2.0)
    assert not thread.is_alive()
    assert manager._record_path("live").exists()
    assert not stale_path.exists()
    assert {event for event, _ in events} == {"project_reconcile_owner_alive", "project_reconcile_result"}


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        test_cleanup_uses_exact_project_label_and_releases_claim(Path(td) / "one")
    with tempfile.TemporaryDirectory() as td:
        test_empty_cleanup_is_success(Path(td) / "two")
    with tempfile.TemporaryDirectory() as td:
        test_reconcile_skips_live_owner_and_cleans_stale(Path(td) / "three")
    print("ok")


if __name__ == "__main__":
    main()
