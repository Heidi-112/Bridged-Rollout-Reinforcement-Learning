#!/usr/bin/env python3
"""Read-only audit of image-cache references after interrupted rollouts."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any


def _process_parent(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("PPid:"):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return None


def _descends_from(pid: int, ancestor: int) -> bool:
    seen: set[int] = set()
    while pid > 1 and pid not in seen:
        if pid == ancestor:
            return True
        seen.add(pid)
        parent = _process_parent(pid)
        if parent is None:
            return False
        pid = parent
    return False


def load_active_wrapper_rollout_ids(server_pid: int) -> set[str]:
    rollout_ids: set[str] = set()
    for proc_dir in Path("/proc").iterdir():
        if not proc_dir.name.isdigit():
            continue
        pid = int(proc_dir.name)
        try:
            cmdline = (proc_dir / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            if "image_cache_runner.py" not in cmdline:
                continue
            if server_pid > 0 and not _descends_from(pid, server_pid):
                continue
            environ = (proc_dir / "environ").read_bytes().split(b"\0")
        except OSError:
            continue
        for item in environ:
            if item.startswith(b"ROLL_ID="):
                rollout_id = item.split(b"=", 1)[1].decode(errors="replace").strip()
                if rollout_id:
                    rollout_ids.add(rollout_id)
    return rollout_ids


def load_running_trial_container_rollout_ids() -> set[str]:
    proc = subprocess.run(
        ["docker", "ps", "--format", '{{.Label "com.docker.compose.project"}}'],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"docker ps failed: {proc.stderr[-1000:]}")
    rollout_ids: set[str] = set()
    for project in proc.stdout.splitlines():
        project = project.strip()
        if project.endswith("__env"):
            rollout_ids.add(project[: -len("__env")])
    return rollout_ids


def _existing_refs(state: dict[str, Any]) -> list[str]:
    existing: list[str] = []
    refs = list(state.get("local_tags") or []) + list(state.get("digest_refs") or [])
    for ref in dict.fromkeys(str(item) for item in refs if item):
        proc = subprocess.run(
            ["docker", "image", "inspect", ref],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if proc.returncode == 0:
            existing.append(ref)
    return existing


def classify_ref_state(
    state: dict[str, Any], active_wrappers: set[str], active_containers: set[str]
) -> tuple[str, list[str]]:
    active = {str(item) for item in state.get("active_rollouts") or [] if item}
    live = active & (active_wrappers | active_containers)
    if live:
        return "active", sorted(live)
    if active:
        return "stale_candidate", sorted(active)
    existing = _existing_refs(state)
    if not existing:
        return "missing_image", []
    return "inactive", existing


def render_report(meta_dir: Path, server_pid: int) -> dict[str, Any]:
    wrappers = load_active_wrapper_rollout_ids(server_pid)
    containers = load_running_trial_container_rollout_ids()
    records: list[dict[str, Any]] = []
    refs_dir = meta_dir / "refs"
    for path in sorted(refs_dir.glob("*.json")) if refs_dir.exists() else []:
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                raise ValueError("metadata root is not an object")
            classification, evidence = classify_ref_state(state, wrappers, containers)
            records.append(
                {
                    "digest_key": path.stem,
                    "classification": classification,
                    "active_rollouts": state.get("active_rollouts") or [],
                    "evidence": evidence,
                }
            )
        except Exception as exc:
            records.append({"digest_key": path.stem, "classification": "invalid", "error": str(exc)})
    counts = Counter(record["classification"] for record in records)
    return {
        "meta_dir": str(meta_dir),
        "server_pid": server_pid,
        "active_wrapper_rollout_ids": sorted(wrappers),
        "running_container_rollout_ids": sorted(containers),
        "counts": dict(sorted(counts.items())),
        "records": records,
        "repair_performed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--meta-dir",
        default=os.getenv("HARBOR_IMAGE_CACHE_META", "/var/lib/roll-harbor-image-cache"),
    )
    parser.add_argument("--server-pid", type=int, default=0)
    parser.add_argument("--output")
    args = parser.parse_args()
    report = render_report(Path(args.meta_dir), args.server_pid)
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
