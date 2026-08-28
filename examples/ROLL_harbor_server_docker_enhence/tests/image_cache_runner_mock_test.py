"""Mocked tests for image_cache_runner managed image cleanup.

This is intentionally self-contained and does not require Docker or Harbor.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import tempfile
from pathlib import Path


def load_runner():
    path = Path(__file__).resolve().parents[1] / "image_cache_runner.py"
    spec = importlib.util.spec_from_file_location("image_cache_runner", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeDocker:
    def __init__(self):
        self.refs: dict[str, dict[str, object]] = {}
        self.calls: list[list[str]] = []
        self.fail_rm: set[str] = set()

    def add(self, ref: str, *, digest: str, image_id: str, size: int = 100) -> None:
        self.refs[ref] = {"digest": digest, "id": image_id, "size": size}

    def exists(self, ref: str) -> bool:
        return ref in self.refs

    def __call__(self, *args: str, timeout=None, check: bool = True):
        del timeout
        cmd = list(args)
        self.calls.append(cmd)
        rc = 0
        stdout = ""
        stderr = ""

        if cmd[:2] == ["image", "inspect"]:
            ref = cmd[2]
            data = self.refs.get(ref)
            if data is None:
                rc = 1
                stderr = "No such image"
            elif "--format" in cmd:
                fmt = cmd[cmd.index("--format") + 1]
                if fmt == "{{json .RepoDigests}}":
                    digest = str(data["digest"])
                    repo = ref.split("@", 1)[0] if "@" in ref else "registry.example.invalid:5000/terminal-bench/2.1/task"
                    stdout = json.dumps([f"{repo}@{digest}"])
                elif fmt == "{{.Size}}":
                    stdout = str(data["size"])
                elif fmt == "{{.Id}}":
                    stdout = str(data["id"])
            else:
                stdout = json.dumps([data])

        elif cmd[0] == "pull":
            ref = cmd[1]
            digest = ref.split("@", 1)[1]
            self.add(ref, digest=digest, image_id=f"sha256:{digest[-12:]}", size=100)

        elif cmd[0] == "tag":
            source, target = cmd[1], cmd[2]
            if source not in self.refs:
                rc = 1
                stderr = "source missing"
            else:
                self.refs[target] = dict(self.refs[source])

        elif cmd[:2] == ["image", "rm"]:
            ref = cmd[2]
            if ref in self.fail_rm:
                rc = 1
                stderr = "conflict: image is used by a container"
            elif ref in self.refs:
                del self.refs[ref]
            else:
                rc = 1
                stderr = "No such image"

        if check and rc != 0:
            raise RuntimeError(stderr)
        return subprocess.CompletedProcess(["docker", *cmd], rc, stdout=stdout, stderr=stderr)


def install_fake(runner, fake: FakeDocker):
    runner.docker = fake
    runner.docker_root_free_bytes = lambda: 10**12


def test_read_ref_normalizes_old_meta(runner):
    with tempfile.TemporaryDirectory() as td:
        meta = Path(td)
        digest_key = runner.safe_name("sha256:abc")
        path = meta / "refs" / f"{digest_key}.json"
        path.parent.mkdir()
        path.write_text(
            json.dumps(
                {
                    "digest": "sha256:abc",
                    "active_rollouts": ["r1", "r1", "r2"],
                    "refcount": 99,
                    "local_tags": ["a:1", "a:1"],
                }
            )
        )
        state = runner.read_ref(meta, digest_key)
        assert state["active_rollouts"] == ["r1", "r2"]
        assert state["refcount"] == 2
        assert state["local_tags"] == ["a:1"]
        assert state["digest_refs"] == []


def test_ensure_image_partial_hit_local_only(runner):
    fake = FakeDocker()
    install_fake(runner, fake)
    digest = "sha256:abc123"
    local_tag = "xiangyangli/task:20260204"
    digest_ref = f"registry.example.invalid:5000/terminal-bench/2.1/task@{digest}"
    fake.add(local_tag, digest=digest, image_id="sha256:image-a")

    with tempfile.TemporaryDirectory() as td:
        meta = Path(td)
        result = runner.ensure_image(
            {
                "name": "registry.example.invalid:5000/terminal-bench/2.1/task:tb2.1-x",
                "digest": digest,
                "local_tag": local_tag,
            },
            meta_dir=meta,
            rollout_id="r1",
            pull_timeout=1,
        )
        assert result["cache_hit"] is True
        assert result["source_ref"] == local_tag
        assert not any(call[:1] == ["tag"] and call[1] == digest_ref for call in fake.calls)
        state = runner.read_ref(meta, runner.safe_name(digest))
        assert state["digest_refs"] == [digest_ref]


def test_ensure_image_digest_hit_tags_local(runner):
    fake = FakeDocker()
    install_fake(runner, fake)
    digest = "sha256:def456"
    local_tag = "xiangyangli/task:20260204"
    digest_ref = f"registry.example.invalid:5000/terminal-bench/2.1/task@{digest}"
    fake.add(digest_ref, digest=digest, image_id="sha256:image-b")

    with tempfile.TemporaryDirectory() as td:
        result = runner.ensure_image(
            {
                "name": "registry.example.invalid:5000/terminal-bench/2.1/task:tb2.1-y",
                "digest": digest,
                "local_tag": local_tag,
            },
            meta_dir=Path(td),
            rollout_id="r1",
            pull_timeout=1,
        )
        assert result["cache_hit"] is True
        assert fake.exists(local_tag)
        assert any(call[:3] == ["tag", digest_ref, local_tag] for call in fake.calls)


def test_maybe_prune_removes_refs_in_order_and_converges(runner):
    fake = FakeDocker()
    install_fake(runner, fake)
    with tempfile.TemporaryDirectory() as td:
        meta = Path(td)
        for idx in range(3):
            digest = f"sha256:d{idx}"
            digest_key = runner.safe_name(digest)
            local = f"xiangyangli/task{idx}:20260204"
            digest_ref = f"registry.example.invalid:5000/terminal-bench/2.1/task{idx}@{digest}"
            fake.add(local, digest=digest, image_id=f"sha256:image-{idx}", size=40)
            fake.add(digest_ref, digest=digest, image_id=f"sha256:image-{idx}", size=40)
            runner.write_ref(
                meta,
                digest_key,
                {
                    "digest": digest,
                    "active_rollouts": [],
                    "refcount": 0,
                    "local_tags": [local],
                    "digest_refs": [digest_ref],
                    "last_used": float(idx),
                },
            )

        removed = runner.maybe_prune(meta, min_free=0, max_bytes=50)
        rm_calls = [call for call in fake.calls if call[:2] == ["image", "rm"]]
        assert len(removed) == 4
        assert rm_calls[0][2] == "xiangyangli/task0:20260204"
        assert rm_calls[1][2].startswith("registry.example.invalid:5000/terminal-bench/2.1/task0@")
        assert rm_calls[2][2] == "xiangyangli/task1:20260204"
        assert rm_calls[3][2].startswith("registry.example.invalid:5000/terminal-bench/2.1/task1@")
        assert runner.managed_total_bytes(meta) == 40


def test_maybe_prune_skips_active_after_lock_reread(runner):
    fake = FakeDocker()
    install_fake(runner, fake)
    with tempfile.TemporaryDirectory() as td:
        meta = Path(td)
        digest = "sha256:active"
        digest_key = runner.safe_name(digest)
        local = "xiangyangli/active:20260204"
        digest_ref = f"registry.example.invalid:5000/terminal-bench/2.1/active@{digest}"
        fake.add(local, digest=digest, image_id="sha256:active", size=100)
        runner.write_ref(
            meta,
            digest_key,
            {
                "digest": digest,
                "active_rollouts": ["r1"],
                "refcount": 1,
                "local_tags": [local],
                "digest_refs": [digest_ref],
                "last_used": 0.0,
            },
        )
        assert runner.maybe_prune(meta, min_free=0, max_bytes=1) == []
        assert not [call for call in fake.calls if call[:2] == ["image", "rm"]]


def test_maybe_prune_records_failed_refs_for_retry(runner):
    fake = FakeDocker()
    install_fake(runner, fake)
    with tempfile.TemporaryDirectory() as td:
        meta = Path(td)
        digest = "sha256:fail"
        digest_key = runner.safe_name(digest)
        local = "xiangyangli/fail:20260204"
        digest_ref = f"registry.example.invalid:5000/terminal-bench/2.1/fail@{digest}"
        fake.add(local, digest=digest, image_id="sha256:fail", size=100)
        fake.fail_rm.add(local)
        runner.write_ref(
            meta,
            digest_key,
            {
                "digest": digest,
                "active_rollouts": [],
                "refcount": 0,
                "local_tags": [local],
                "digest_refs": [digest_ref],
                "last_used": 0.0,
            },
        )
        runner.maybe_prune(meta, min_free=0, max_bytes=1)
        state = runner.read_ref(meta, digest_key)
        assert state["local_tags"] == [local]
        events = [json.loads(line) for line in (meta / "events.jsonl").read_text().splitlines()]
        assert events[-1]["failed_refs"][0]["ref"] == local


def test_maybe_prune_healthy_disk_without_budget_does_not_inspect(runner):
    fake = FakeDocker()
    install_fake(runner, fake)
    with tempfile.TemporaryDirectory() as td:
        meta = Path(td)
        runner.write_ref(
            meta,
            runner.safe_name("sha256:healthy"),
            {
                "digest": "sha256:healthy",
                "active_rollouts": [],
                "refcount": 0,
                "local_tags": ["tmax/healthy:latest"],
                "digest_refs": [],
                "last_used": 0.0,
            },
        )
        assert runner.maybe_prune(meta, min_free=1, max_bytes=0) == []
        assert not [call for call in fake.calls if call[:2] == ["image", "inspect"]]


def test_maybe_prune_inventory_inspects_each_ref_once(runner):
    fake = FakeDocker()
    install_fake(runner, fake)
    with tempfile.TemporaryDirectory() as td:
        meta = Path(td)
        for idx in range(20):
            digest = f"sha256:linear-{idx}"
            local = f"tmax/linear-{idx}:latest"
            fake.add(local, digest=digest, image_id=f"sha256:linear-{idx}", size=10)
            runner.write_ref(
                meta,
                runner.safe_name(digest),
                {
                    "digest": digest,
                    "active_rollouts": [],
                    "refcount": 0,
                    "local_tags": [local],
                    "digest_refs": [],
                    "last_used": float(idx),
                },
            )
        runner.maybe_prune(meta, min_free=0, max_bytes=100, max_candidates=20, max_wall_time_s=10)
        inspect_calls = [call for call in fake.calls if call[:2] == ["image", "inspect"]]
        assert len(inspect_calls) == 20


def test_maybe_prune_compacts_missing_inactive_metadata(runner):
    fake = FakeDocker()
    install_fake(runner, fake)
    with tempfile.TemporaryDirectory() as td:
        meta = Path(td)
        digest_key = runner.safe_name("sha256:missing")
        runner.write_ref(
            meta,
            digest_key,
            {
                "digest": "sha256:missing",
                "active_rollouts": [],
                "refcount": 0,
                "local_tags": ["tmax/missing:latest"],
                "digest_refs": [],
                "last_used": 0.0,
            },
        )
        runner.maybe_prune(meta, min_free=0, max_bytes=1)
        assert not runner.ref_path(meta, digest_key).exists()
        first_inspects = len([call for call in fake.calls if call[:2] == ["image", "inspect"]])
        runner.maybe_prune(meta, min_free=0, max_bytes=1)
        assert len([call for call in fake.calls if call[:2] == ["image", "inspect"]]) == first_inspects


def test_termination_releases_image_ref_and_is_not_completed(runner):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        meta = root / "meta"
        result_path = root / "result.json"
        contract_path = root / "contract.json"
        manifest_path = root / "manifest.jsonl"
        digest = "sha256:terminated"
        image = {"name": "registry/tmax/task:tag", "digest": digest, "local_tag": "tmax/task:tag"}
        contract_path.write_text(json.dumps({"rollout_id": "r-term", "task_id": "task"}))
        manifest_path.write_text(json.dumps({"task_id": "task", "remote_images": [image]}) + "\n")

        def fake_ensure(_image, *, meta_dir, rollout_id, pull_timeout):
            del pull_timeout
            digest_key = runner.safe_name(digest)
            runner.add_ref(
                meta_dir,
                digest_key,
                rollout_id,
                local_tag="tmax/task:tag",
                digest_ref=f"registry/tmax/task@{digest}",
            )
            return {"cache_hit": True}

        old_env = dict(os.environ)
        old_term = signal.getsignal(signal.SIGTERM)
        old_int = signal.getsignal(signal.SIGINT)
        old_ensure = runner.ensure_image
        old_delegate = runner.delegate_runner
        try:
            os.environ.update(
                {
                    "ROLL_CONTRACT_PATH": str(contract_path),
                    "ROLL_RESULT_PATH": str(result_path),
                    "HARBOR_IMAGE_MANIFEST": str(manifest_path),
                    "HARBOR_IMAGE_CACHE_META": str(meta),
                }
            )
            runner.ensure_image = fake_ensure
            runner.delegate_runner = lambda: runner._raise_graceful_termination(signal.SIGTERM, None)
            assert runner.main() == 128 + signal.SIGTERM
        finally:
            runner.ensure_image = old_ensure
            runner.delegate_runner = old_delegate
            signal.signal(signal.SIGTERM, old_term)
            signal.signal(signal.SIGINT, old_int)
            os.environ.clear()
            os.environ.update(old_env)

        state = runner.read_ref(meta, runner.safe_name(digest))
        result = json.loads(result_path.read_text())
        assert state["refcount"] == 0
        assert state["active_rollouts"] == []
        assert result["status"] == "cancelled"


def main() -> None:
    runner = load_runner()
    test_read_ref_normalizes_old_meta(runner)
    test_ensure_image_partial_hit_local_only(runner)
    test_ensure_image_digest_hit_tags_local(runner)
    test_maybe_prune_removes_refs_in_order_and_converges(runner)
    test_maybe_prune_skips_active_after_lock_reread(runner)
    test_maybe_prune_records_failed_refs_for_retry(runner)
    test_maybe_prune_healthy_disk_without_budget_does_not_inspect(runner)
    test_maybe_prune_inventory_inspects_each_ref_once(runner)
    test_maybe_prune_compacts_missing_inactive_metadata(runner)
    test_termination_releases_image_ref_and_is_not_completed(runner)
    print("ok")


if __name__ == "__main__":
    main()
