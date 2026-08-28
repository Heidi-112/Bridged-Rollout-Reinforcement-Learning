"""Unit tests for the single-instance image cache maintenance worker."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import threading
import time
from pathlib import Path


def load_module():
    path = Path(__file__).resolve().parents[1] / "image_cache_maintenance.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("image_cache_maintenance_tested", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_worker(module, meta: Path, **kwargs):
    options = {
        "meta_dir": meta,
        "min_free": 0,
        "target_free": 0,
        "max_bytes": 0,
        "min_interval_s": 0.0,
        "periodic_interval_s": 60.0,
        "max_candidates": 10,
        "max_wall_time_s": 1.0,
        "enabled": True,
    }
    options.update(kwargs)
    return module.ImageCacheMaintenanceWorker(**options)


def wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition did not become true")


def test_requests_are_coalesced(module):
    with tempfile.TemporaryDirectory() as td:
        worker = make_worker(module, Path(td), min_interval_s=0.2)
        calls = 0
        calls_lock = threading.Lock()

        def fake_run_once():
            nonlocal calls
            with calls_lock:
                calls += 1
            time.sleep(0.05)
            return {"pruned_count": 0, "cache_action_count": 0}

        worker._run_once = fake_run_once
        worker.start()
        for idx in range(100):
            worker.request(f"r-{idx}")
        wait_until(lambda: worker.snapshot()["run_count"] >= 1)
        time.sleep(0.1)
        worker.stop(1.0)
        assert calls <= 2
        assert worker.snapshot()["request_count"] == 100


def test_host_lock_allows_only_one_prune(module):
    with tempfile.TemporaryDirectory() as td:
        meta = Path(td)
        first = make_worker(module, meta)
        second = make_worker(module, meta)
        entered = threading.Event()
        release = threading.Event()
        original_prune = module.maybe_prune
        original_free = module.docker_root_free_bytes

        def blocking_prune(*args, **kwargs):
            entered.set()
            release.wait(2.0)
            return []

        module.maybe_prune = blocking_prune
        module.docker_root_free_bytes = lambda: 10**12
        results: list[dict] = []
        try:
            thread = threading.Thread(target=lambda: results.append(first._run_once()))
            thread.start()
            assert entered.wait(1.0)
            results.append(second._run_once())
            release.set()
            thread.join(1.0)
        finally:
            module.maybe_prune = original_prune
            module.docker_root_free_bytes = original_free
        assert len(results) == 2
        assert sum(bool(item.get("lock_skipped")) for item in results) == 1


def test_worker_survives_maintenance_error(module):
    with tempfile.TemporaryDirectory() as td:
        worker = make_worker(module, Path(td))
        calls = 0

        def flaky_run_once():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("injected")
            return {"pruned_count": 1, "cache_action_count": 0}

        worker._run_once = flaky_run_once
        worker.start()
        worker.request("r-1")
        wait_until(lambda: worker.snapshot()["run_count"] >= 1)
        assert "injected" in str(worker.snapshot()["last_error"])
        worker.request("r-2")
        wait_until(lambda: worker.snapshot()["run_count"] >= 2)
        worker.stop(1.0)
        snapshot = worker.snapshot()
        assert snapshot["last_error"] is None
        assert snapshot["last_pruned_count"] == 1


def test_event_log_failure_does_not_escape_worker(module):
    with tempfile.TemporaryDirectory() as td:
        worker = make_worker(module, Path(td))
        worker._run_once = lambda: (_ for _ in ()).throw(RuntimeError("maintenance failed"))
        original_append = module.append_event
        module.append_event = lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full"))
        try:
            worker._execute_once()
        finally:
            module.append_event = original_append
        snapshot = worker.snapshot()
        assert snapshot["running"] is False
        assert "maintenance failed" in str(snapshot["last_error"])


def main() -> None:
    module = load_module()
    test_requests_are_coalesced(module)
    test_host_lock_allows_only_one_prune(module)
    test_worker_survives_maintenance_error(module)
    test_event_log_failure_does_not_escape_worker(module)
    print("ok")


if __name__ == "__main__":
    main()
