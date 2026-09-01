"""Verify rollout completion is published before image-cache maintenance."""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path


def load_server_module():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("roll_server_tested", root / "server.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class BlockingMaintenance:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def request(self, _rollout_id: str) -> None:
        self.entered.set()
        self.release.wait(2.0)


class RecordingMaintenance:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[str] = []

    def request(self, rollout_id: str) -> None:
        with self.lock:
            self.requests.append(rollout_id)


class RecordingCleanup:
    def __init__(self, events: list[str] | None = None) -> None:
        self.events = events if events is not None else []

    def cleanup(self, rollout_id: str, *, reason: str):
        self.events.append(f"cleanup:{rollout_id}:{reason}")
        return {
            "ok": True,
            "rollout_id": rollout_id,
            "project": f"{rollout_id}__env",
            "reason": reason,
            "before": {"containers": [], "networks": [], "volumes": []},
            "after": {"containers": [], "networks": [], "volumes": []},
            "actions": [],
            "errors": [],
            "elapsed_s": 0.0,
        }

    @staticmethod
    def log_fields(result):
        return {"rollout_id": result["rollout_id"], "ok": result["ok"]}


class BlockingCleanup(RecordingCleanup):
    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def cleanup(self, rollout_id: str, *, reason: str):
        self.entered.set()
        self.release.wait(2.0)
        return super().cleanup(rollout_id, reason=reason)


def make_state(server, rollout_id: str):
    return server.registry.create_pending(
        {"rollout_id": rollout_id, "task_id": "task", "session_api_key": "test", "timeout_s": 60},
        f"{rollout_id}:start",
    )[0]


def test_completion_precedes_blocking_maintenance(module):
    os.environ["ROLL_IMAGE_CACHE_MAINTENANCE_ENABLED"] = "0"
    os.environ["ROLL_HARBOR_PROJECT_CLEANUP_ENABLED"] = "0"
    server = module.RollServer(host="127.0.0.1", port=18081, max_concurrent=1)
    state = make_state(server, "r-order")
    completed = threading.Event()
    maintenance = BlockingMaintenance()
    server.image_cache_maintenance = maintenance
    events: list[str] = []
    server.project_cleanup = RecordingCleanup(events)
    server._run_external = lambda _state: ("completed", 1.0, None, {"test": True})
    server._complete_via_local_proxy = lambda _state: (events.append("complete"), completed.set())

    thread = threading.Thread(target=server._run_and_report, args=(state,))
    thread.start()
    assert maintenance.entered.wait(1.0)
    assert completed.is_set()
    assert events[0].startswith("cleanup:r-order:")
    assert events[1] == "complete"
    assert state.status == "completed"
    assert state.reward == 1.0
    assert server.registry.ledger.capacity_used == 0
    assert thread.is_alive()
    maintenance.release.set()
    thread.join(1.0)
    assert not thread.is_alive()


def test_capacity_releases_for_32_completions(module):
    os.environ["ROLL_IMAGE_CACHE_MAINTENANCE_ENABLED"] = "0"
    os.environ["ROLL_HARBOR_PROJECT_CLEANUP_ENABLED"] = "0"
    server = module.RollServer(host="127.0.0.1", port=18081, max_concurrent=32)
    maintenance = RecordingMaintenance()
    server.image_cache_maintenance = maintenance
    server.project_cleanup = RecordingCleanup()
    server._run_external = lambda _state: ("completed", 1.0, None, {})
    server._complete_via_local_proxy = lambda _state: None
    states = [make_state(server, f"r-{idx}") for idx in range(32)]
    threads = [threading.Thread(target=server._run_and_report, args=(state,)) for state in states]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2.0)
        assert not thread.is_alive()
    assert server.registry.ledger.capacity_used == 0
    assert len(maintenance.requests) == 32
    assert all(state.reward == 1.0 for state in states)


def test_capacity_is_held_until_cleanup_finishes(module):
    os.environ["ROLL_IMAGE_CACHE_MAINTENANCE_ENABLED"] = "0"
    os.environ["ROLL_HARBOR_PROJECT_CLEANUP_ENABLED"] = "0"
    server = module.RollServer(host="127.0.0.1", port=18081, max_concurrent=1)
    state = make_state(server, "r-capacity")
    cleanup = BlockingCleanup()
    server.project_cleanup = cleanup
    server.image_cache_maintenance = RecordingMaintenance()
    server._run_external = lambda _state: ("completed", 1.0, None, {})
    server._complete_via_local_proxy = lambda _state: None

    thread = threading.Thread(target=server._run_and_report, args=(state,))
    thread.start()
    assert cleanup.entered.wait(1.0)
    assert server.registry.ledger.capacity_used == 1
    assert state.terminal_written is False
    cleanup.release.set()
    thread.join(1.0)
    assert not thread.is_alive()
    assert server.registry.ledger.capacity_used == 0
    assert state.terminal_written is True


def test_cancel_without_live_worker_uses_cleanup_before_terminal(module):
    os.environ["ROLL_IMAGE_CACHE_MAINTENANCE_ENABLED"] = "0"
    os.environ["ROLL_HARBOR_PROJECT_CLEANUP_ENABLED"] = "0"
    server = module.RollServer(host="127.0.0.1", port=18081, max_concurrent=1)
    state = make_state(server, "r-orphan-cancel")
    events: list[str] = []
    server.project_cleanup = RecordingCleanup(events)
    server.image_cache_maintenance = RecordingMaintenance()
    server._complete_via_local_proxy = lambda _state: events.append("complete")

    status, _body = server.cancel(state.rollout_id)
    assert status == 200
    assert state.done.wait(1.0)
    assert state.status == "cancelled"
    assert state.cleanup_ok is True
    assert events[0].startswith("cleanup:r-orphan-cancel:orphan:request")
    assert events[1] == "complete"
    assert server.registry.ledger.capacity_used == 0


def test_deadline_without_live_worker_uses_cleanup(module):
    os.environ["ROLL_IMAGE_CACHE_MAINTENANCE_ENABLED"] = "0"
    os.environ["ROLL_HARBOR_PROJECT_CLEANUP_ENABLED"] = "0"
    server = module.RollServer(host="127.0.0.1", port=18081, max_concurrent=1)
    state = make_state(server, "r-orphan-deadline")
    state.deadline_mono = module.time.monotonic()
    server.project_cleanup = RecordingCleanup()
    server.image_cache_maintenance = RecordingMaintenance()
    server._complete_via_local_proxy = lambda _state: None

    server._watchdog(state)
    assert state.done.wait(1.0)
    assert state.status == "cancelled"
    assert state.error_kind == "deadline"
    assert state.metrics["project_cleanup"]["ok"] is True


def test_control_auth_protects_metadata_and_rollout_routes(module):
    os.environ["ROLL_IMAGE_CACHE_MAINTENANCE_ENABLED"] = "0"
    os.environ["ROLL_HARBOR_PROJECT_CLEANUP_ENABLED"] = "0"
    os.environ["ROLL_CONTROL_AUTH"] = "control-secret"
    server = module.RollServer(host="127.0.0.1", port=0, max_concurrent=1)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), module.make_handler(server))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/healthz", timeout=2) as response:
            assert response.status == 200
        try:
            urllib.request.urlopen(f"{base}/metadata", timeout=2)
            raise AssertionError("metadata unexpectedly accepted without control auth")
        except urllib.error.HTTPError as exc:
            assert exc.code == 401
        try:
            urllib.request.urlopen(f"{base}/rollout/missing/status", timeout=2)
            raise AssertionError("rollout status unexpectedly accepted without control auth")
        except urllib.error.HTTPError as exc:
            assert exc.code == 401
        request = urllib.request.Request(
            f"{base}/metadata",
            headers={"Authorization": "Bearer control-secret"},
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            assert response.status == 200
        status_request = urllib.request.Request(
            f"{base}/rollout/missing/status",
            headers={"Authorization": "Bearer control-secret"},
        )
        try:
            urllib.request.urlopen(status_request, timeout=2)
            raise AssertionError("missing rollout unexpectedly returned success")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)
        os.environ.pop("ROLL_CONTROL_AUTH", None)


def main() -> None:
    module = load_server_module()
    test_completion_precedes_blocking_maintenance(module)
    test_capacity_releases_for_32_completions(module)
    test_capacity_is_held_until_cleanup_finishes(module)
    test_cancel_without_live_worker_uses_cleanup_before_terminal(module)
    test_deadline_without_live_worker_uses_cleanup(module)
    test_control_auth_protects_metadata_and_rollout_routes(module)
    print("ok")


if __name__ == "__main__":
    main()
