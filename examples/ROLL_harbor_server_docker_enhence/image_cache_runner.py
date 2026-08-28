"""Docker image cache wrapper for ROLL_harbor_server.

This runner is intended to be used through ROLL_HARBOR_RUN_CMD.  It prepares
Terminal-Bench task images from a registry-backed manifest, then delegates the
actual Harbor execution to run_harbor_task.py.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_result(status: str, reward: float | None, error_kind: str | None, metrics: dict[str, Any]) -> None:
    result_path = os.environ.get("ROLL_RESULT_PATH")
    if not result_path:
        raise RuntimeError("ROLL_RESULT_PATH is required")
    Path(result_path).write_text(
        json.dumps(
            {
                "status": status,
                "reward": reward,
                "error_kind": error_kind,
                "metrics": metrics,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def run(cmd: list[str], *, timeout: float | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"command failed rc={proc.returncode}: {' '.join(cmd)}\nstdout={proc.stdout[-2000:]}\nstderr={proc.stderr[-2000:]}"
        )
    return proc


def docker(*args: str, timeout: float | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return run(["docker", *args], timeout=timeout, check=check)


def docker_image_exists(ref: str) -> bool:
    return docker("image", "inspect", ref, check=False).returncode == 0


def inspect_repo_digests(ref: str) -> list[str]:
    proc = docker("image", "inspect", ref, "--format", "{{json .RepoDigests}}", check=False)
    if proc.returncode != 0:
        return []
    try:
        value = json.loads(proc.stdout.strip())
    except json.JSONDecodeError:
        return []
    return [str(x) for x in value or []]


def local_digest_exists(digest: str, refs: list[str]) -> bool:
    return first_existing_digest_ref(digest, refs) is not None


def first_existing_digest_ref(digest: str, refs: list[str]) -> str | None:
    suffix = f"@{digest}"
    for ref in refs:
        if not ref:
            continue
        if docker_image_exists(ref) and any(x.endswith(suffix) for x in inspect_repo_digests(ref)):
            return ref
    return None


def safe_name(value: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in value)


def repo_from_ref(ref: str) -> str:
    slash = ref.rfind("/")
    colon = ref.rfind(":")
    if colon > slash:
        return ref[:colon]
    return ref


@contextlib.contextmanager
def file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def append_event(meta_dir: Path, event: dict[str, Any]) -> None:
    event = {"ts": time.time(), **event}
    events = meta_dir / "events.jsonl"
    events.parent.mkdir(parents=True, exist_ok=True)
    with events.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            keys = {
                str(entry.get("manifest_key") or ""),
                f"{entry.get('dataset')}/{entry.get('task_name')}",
                f"{entry.get('dataset')}/{entry.get('task_id')}",
                str(entry.get("task_name") or ""),
                str(entry.get("task_id") or ""),
            }
            for key in keys:
                if key and key != "None/None":
                    entries[key] = entry
            if not keys:
                raise ValueError(f"manifest entry at line {line_no} has no usable key")
    return entries


def task_basename(params: dict[str, Any]) -> str | None:
    task_path = params.get("task_path")
    if not task_path:
        return None
    return Path(str(task_path)).name


def manifest_lookup(manifest: dict[str, dict[str, Any]], contract: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    params = contract.get("rollout_params") if isinstance(contract.get("rollout_params"), dict) else {}
    candidates = [
        params.get("image_manifest_key"),
        f"{params.get('dataset')}/{params.get('task_name')}" if params.get("dataset") and params.get("task_name") else None,
        f"{params.get('dataset')}/{contract.get('task_id')}" if params.get("dataset") and contract.get("task_id") else None,
        params.get("task_name"),
        contract.get("task_id"),
        task_basename(params),
    ]
    for key in candidates:
        if key and str(key) in manifest:
            return str(key), manifest[str(key)]
    raise KeyError(f"image manifest entry not found; tried {[x for x in candidates if x]}")


def ref_path(meta_dir: Path, digest_key: str) -> Path:
    return meta_dir / "refs" / f"{digest_key}.json"


def read_ref(meta_dir: Path, digest_key: str) -> dict[str, Any]:
    path = ref_path(meta_dir, digest_key)
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
    else:
        state = {"digest": digest_key}
    active = sorted(set(str(x) for x in state.get("active_rollouts") or []))
    local_tags = sorted(set(str(x) for x in state.get("local_tags") or [] if x))
    digest_refs = sorted(set(str(x) for x in state.get("digest_refs") or [] if x))
    state["digest"] = str(state.get("digest") or digest_key)
    state["active_rollouts"] = active
    state["refcount"] = len(active)
    state["local_tags"] = local_tags
    state["digest_refs"] = digest_refs
    state.setdefault("last_used", 0.0)
    return state


def write_ref(meta_dir: Path, digest_key: str, state: dict[str, Any]) -> None:
    path = ref_path(meta_dir, digest_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def add_ref(meta_dir: Path, digest_key: str, rollout_id: str, *, local_tag: str, digest_ref: str) -> None:
    state = read_ref(meta_dir, digest_key)
    active = set(str(x) for x in state.get("active_rollouts") or [])
    active.add(rollout_id)
    local_tags = set(str(x) for x in state.get("local_tags") or [])
    if local_tag:
        local_tags.add(local_tag)
    digest_refs = set(str(x) for x in state.get("digest_refs") or [])
    if digest_ref:
        digest_refs.add(digest_ref)
    state.update(
        {
            "active_rollouts": sorted(active),
            "refcount": len(active),
            "local_tags": sorted(local_tags),
            "digest_refs": sorted(digest_refs),
            "last_used": time.time(),
        }
    )
    write_ref(meta_dir, digest_key, state)


def remove_ref(meta_dir: Path, digest_key: str, rollout_id: str) -> None:
    state = read_ref(meta_dir, digest_key)
    active = set(str(x) for x in state.get("active_rollouts") or [])
    active.discard(rollout_id)
    state.update({"active_rollouts": sorted(active), "refcount": len(active), "last_used": time.time()})
    write_ref(meta_dir, digest_key, state)


def image_size_bytes(ref: str) -> int:
    proc = docker("image", "inspect", ref, "--format", "{{.Size}}", check=False)
    if proc.returncode != 0:
        return 0
    try:
        return int(proc.stdout.strip())
    except ValueError:
        return 0


def inspect_managed_ref(ref: str) -> dict[str, Any]:
    """Inspect one image ref once and normalize the fields used by maintenance."""

    proc = docker("image", "inspect", ref, check=False)
    if proc.returncode != 0:
        return {"ref": ref, "exists": False, "image_id": None, "size": 0}
    try:
        payload = json.loads(proc.stdout)
        data = payload[0] if isinstance(payload, list) else payload
        image_id = str(data.get("Id") or data.get("id") or "")
        size = int(data.get("Size") or data.get("size") or 0)
    except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
        image_id = ""
        size = 0
    return {
        "ref": ref,
        "exists": True,
        "image_id": image_id or f"ref:{ref}",
        "size": max(0, size),
    }


def docker_root_free_bytes() -> int:
    docker_root = os.getenv("HARBOR_IMAGE_DOCKER_ROOT", "/var/lib/docker")
    usage = shutil.disk_usage(docker_root)
    return int(usage.free)


def docker_system_df() -> dict[str, str]:
    proc = docker("system", "df", check=False)
    return {"stdout": proc.stdout[-4000:], "stderr": proc.stderr[-4000:], "returncode": str(proc.returncode)}


def managed_refs(meta_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    refs_dir = meta_dir / "refs"
    if not refs_dir.exists():
        return []
    items: list[tuple[str, dict[str, Any]]] = []
    for path in refs_dir.glob("*.json"):
        try:
            items.append((path.stem, read_ref(meta_dir, path.stem)))
        except Exception:
            continue
    return items


def managed_refs_ordered(state: dict[str, Any]) -> list[str]:
    ordered: list[str] = []
    for ref in state.get("local_tags") or []:
        if ref and str(ref) not in ordered:
            ordered.append(str(ref))
    for ref in state.get("digest_refs") or []:
        if ref and str(ref) not in ordered:
            ordered.append(str(ref))
    return ordered


def build_managed_inventory(
    meta_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, int], dict[str, int], int]:
    """Build one maintenance snapshot while inspecting every unique ref at most once."""

    entries: list[dict[str, Any]] = []
    ref_info: dict[str, dict[str, Any]] = {}
    for digest_key, state in managed_refs(meta_dir):
        refs = managed_refs_ordered(state)
        for ref in refs:
            if ref not in ref_info:
                ref_info[ref] = inspect_managed_ref(ref)
        entries.append({"digest_key": digest_key, "state": state, "refs": refs})

    image_sizes: dict[str, int] = {}
    image_refcounts: dict[str, int] = {}
    for info in ref_info.values():
        if not info["exists"]:
            continue
        image_id = str(info["image_id"])
        image_sizes[image_id] = max(image_sizes.get(image_id, 0), int(info["size"]))
        image_refcounts[image_id] = image_refcounts.get(image_id, 0) + 1
    total = sum(image_sizes.values())
    return entries, ref_info, image_sizes, image_refcounts, total


def managed_total_bytes(meta_dir: Path) -> int:
    return build_managed_inventory(meta_dir)[-1]


def prune_satisfied(*, free: int, total: int, min_free: int, max_bytes: int) -> bool:
    return free >= min_free and (max_bytes <= 0 or total <= max_bytes)


def maybe_prune(
    meta_dir: Path,
    *,
    min_free: int,
    max_bytes: int,
    target_free: int | None = None,
    max_candidates: int = 100,
    max_wall_time_s: float = 30.0,
) -> list[str]:
    initial_free = docker_root_free_bytes()
    if max_bytes <= 0 and initial_free >= min_free:
        return []

    target_free = min_free if target_free is None else max(min_free, target_free)
    required_free = target_free if initial_free < min_free else min_free
    entries, ref_info, image_sizes, image_refcounts, total = build_managed_inventory(meta_dir)
    for candidate in entries:
        refs = candidate["refs"]
        if not refs or not all(not ref_info[ref]["exists"] for ref in refs):
            continue
        digest_key = str(candidate["digest_key"])
        with file_lock(meta_dir / "locks" / f"{digest_key}.lock"):
            state = read_ref(meta_dir, digest_key)
            if int(state.get("refcount") or 0) > 0 or state.get("active_rollouts"):
                continue
            current_refs = managed_refs_ordered(state)
            for ref in current_refs:
                if ref not in ref_info:
                    ref_info[ref] = inspect_managed_ref(ref)
            if all(not ref_info[ref]["exists"] for ref in current_refs):
                ref_path(meta_dir, digest_key).unlink(missing_ok=True)
                append_event(meta_dir, {"event": "stale_ref_compacted", "digest": state.get("digest")})
    if prune_satisfied(free=initial_free, total=total, min_free=required_free, max_bytes=max_bytes):
        return []

    pruned: list[str] = []
    started = time.monotonic()
    processed = 0
    candidates = sorted(entries, key=lambda x: float(x["state"].get("last_used") or 0.0))
    for candidate in candidates:
        if max_candidates > 0 and processed >= max_candidates:
            break
        if max_wall_time_s > 0 and time.monotonic() - started >= max_wall_time_s:
            break

        digest_key = str(candidate["digest_key"])
        lock_path = meta_dir / "locks" / f"{digest_key}.lock"
        with file_lock(lock_path):
            state = read_ref(meta_dir, digest_key)
            if int(state.get("refcount") or 0) > 0 or state.get("active_rollouts"):
                continue
            refs = managed_refs_ordered(state)
            if not refs:
                ref_path(meta_dir, digest_key).unlink(missing_ok=True)
                continue

            processed += 1
            free_before = docker_root_free_bytes()
            removed: list[str] = []
            missing: list[str] = []
            failed: list[dict[str, str]] = []
            observed_image_ids_before: dict[str, str] = {}

            for ref in refs:
                if ref not in ref_info:
                    ref_info[ref] = inspect_managed_ref(ref)
                info = ref_info[ref]
                if info["exists"]:
                    observed_image_ids_before[ref] = str(info["image_id"])

            for ref in refs:
                info = ref_info[ref]
                if not info["exists"]:
                    missing.append(ref)
                    continue
                proc = docker("image", "rm", ref, check=False)
                if proc.returncode == 0:
                    removed.append(ref)
                    info["exists"] = False
                else:
                    stderr = proc.stderr[-1000:]
                    if "No such image" in stderr or "No such object" in stderr:
                        missing.append(ref)
                        info["exists"] = False
                    else:
                        failed.append({"ref": ref, "stderr": stderr})

                if not info["exists"] and info.get("image_id"):
                    image_id = str(info["image_id"])
                    image_refcounts[image_id] = max(0, image_refcounts.get(image_id, 1) - 1)
                    if image_refcounts[image_id] == 0:
                        total = max(0, total - image_sizes.get(image_id, 0))

            free_after = docker_root_free_bytes()
            refs_absent = {ref: not bool(ref_info[ref]["exists"]) for ref in refs}
            remaining = {item["ref"] for item in failed}
            state["local_tags"] = [str(ref) for ref in state.get("local_tags") or [] if str(ref) in remaining]
            state["digest_refs"] = [str(ref) for ref in state.get("digest_refs") or [] if str(ref) in remaining]
            state["last_used"] = time.time()
            if not remaining:
                ref_path(meta_dir, digest_key).unlink(missing_ok=True)
            else:
                write_ref(meta_dir, digest_key, state)
            append_event(
                meta_dir,
                {
                    "event": "image_ref_pruned",
                    "digest": state.get("digest"),
                    "removed_refs": removed,
                    "missing_refs": missing,
                    "failed_refs": failed,
                    "refs_absent": refs_absent,
                    "managed_refs_absent": all(refs_absent.values()),
                    "digest_refs_absent": all(refs_absent.get(str(ref), True) for ref in candidate["state"].get("digest_refs") or []),
                    "observed_image_ids_before": observed_image_ids_before,
                    "free_before": free_before,
                    "free_after": free_after,
                },
            )
            pruned.extend(removed)
        if prune_satisfied(free=free_after, total=total, min_free=required_free, max_bytes=max_bytes):
            break
    return pruned


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def maybe_prune_docker_cache(*, min_free: int, meta_dir: Path) -> list[dict[str, Any]]:
    """Prune Docker caches when local Docker root is still below the free-space watermark."""

    actions: list[dict[str, Any]] = []
    if min_free <= 0 or docker_root_free_bytes() >= min_free:
        return actions

    timeout = float(os.getenv("HARBOR_IMAGE_PRUNE_TIMEOUT_S", "300"))

    dangling_enabled = _env_bool("HARBOR_IMAGE_PRUNE_DANGLING_IMAGES", True)
    if dangling_enabled:
        proc = docker("image", "prune", "-f", timeout=timeout, check=False)
        actions.append(
            {
                "kind": "image_prune",
                "returncode": proc.returncode,
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-4000:],
                "free_after": docker_root_free_bytes(),
            }
        )
        append_event(meta_dir, {"event": "docker_cache_pruned", **actions[-1], "system_df": docker_system_df()})

    if docker_root_free_bytes() >= min_free:
        return actions

    builder_enabled = _env_bool("HARBOR_IMAGE_PRUNE_BUILDER_CACHE", False)
    builder_until = os.getenv("HARBOR_IMAGE_BUILDER_PRUNE_UNTIL", "24h")
    builder_keep = os.getenv("HARBOR_IMAGE_BUILDER_PRUNE_KEEP_STORAGE", "")

    if builder_enabled:
        cmd = ["builder", "prune", "-f"]
        if builder_until:
            cmd.extend(["--filter", f"until={builder_until}"])
        if builder_keep:
            cmd.extend(["--keep-storage", builder_keep])
        proc = docker(*cmd, timeout=timeout, check=False)
        actions.append(
            {
                "kind": "builder_prune",
                "returncode": proc.returncode,
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-4000:],
                "free_after": docker_root_free_bytes(),
            }
        )
        append_event(meta_dir, {"event": "docker_cache_pruned", **actions[-1], "system_df": docker_system_df()})

    if docker_root_free_bytes() >= min_free:
        return actions

    # Conservative by default: remove dangling images/containers/build cache, but
    # do not pass -a and do not prune volumes unless explicitly requested.
    system_enabled = _env_bool("HARBOR_IMAGE_PRUNE_SYSTEM", False)
    if system_enabled:
        cmd = ["system", "prune", "-f"]
        if _env_bool("HARBOR_IMAGE_PRUNE_SYSTEM_ALL", False):
            cmd.append("-a")
        if _env_bool("HARBOR_IMAGE_PRUNE_VOLUMES", False):
            cmd.append("--volumes")
        until = os.getenv("HARBOR_IMAGE_SYSTEM_PRUNE_UNTIL", "")
        if until:
            cmd.extend(["--filter", f"until={until}"])
        proc = docker(*cmd, timeout=timeout, check=False)
        actions.append(
            {
                "kind": "system_prune",
                "returncode": proc.returncode,
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-4000:],
                "free_after": docker_root_free_bytes(),
            }
        )
        append_event(meta_dir, {"event": "docker_cache_pruned", **actions[-1], "system_df": docker_system_df()})

    return actions


def ensure_image(img: dict[str, Any], *, meta_dir: Path, rollout_id: str, pull_timeout: float) -> dict[str, Any]:
    name = str(img["name"])
    digest = str(img["digest"])
    local_tag = str(img.get("local_tag") or img.get("source_declared_image") or "")
    if not local_tag:
        raise ValueError(f"remote image lacks local_tag: {img}")
    digest_key = safe_name(digest)
    repo = repo_from_ref(name)
    digest_ref = f"{repo}@{digest}"
    lock_path = meta_dir / "locks" / f"{digest_key}.lock"
    t0 = time.time()
    with file_lock(lock_path):
        wait_s = time.time() - t0
        add_ref(meta_dir, digest_key, rollout_id, local_tag=local_tag, digest_ref=digest_ref)
        refs = [local_tag, digest_ref, name]
        source_ref = first_existing_digest_ref(digest, refs)
        hit = source_ref is not None
        pull_s = 0.0
        if source_ref is None:
            p0 = time.time()
            docker("pull", digest_ref, timeout=pull_timeout)
            pull_s = time.time() - p0
            source_ref = digest_ref
        if not local_digest_exists(digest, [local_tag]):
            docker("tag", source_ref, local_tag)
        hit_after = local_digest_exists(digest, [local_tag])
        if not hit_after:
            raise RuntimeError(f"digest verification failed for {local_tag} expected {digest}")
        return {
            "name": name,
            "digest": digest,
            "local_tag": local_tag,
            "digest_ref": digest_ref,
            "source_ref": source_ref,
            "cache_hit": hit,
            "wait_s": wait_s,
            "pull_s": pull_s,
        }


def release_images(entry: dict[str, Any], *, meta_dir: Path, rollout_id: str) -> None:
    for img in entry.get("remote_images") or []:
        digest = str(img["digest"])
        digest_key = safe_name(digest)
        lock_path = meta_dir / "locks" / f"{digest_key}.lock"
        with file_lock(lock_path):
            remove_ref(meta_dir, digest_key, rollout_id)


def delegate_runner() -> int:
    runner = os.getenv("HARBOR_IMAGE_DELEGATE_RUN_CMD")
    if not runner:
        runner = f"{sys.executable} {Path(__file__).with_name('run_harbor_task.py')}"
    proc = subprocess.run(runner.split(), env=os.environ)
    return int(proc.returncode)


class GracefulTermination(RuntimeError):
    def __init__(self, signum: int) -> None:
        super().__init__(f"received signal {signum}")
        self.signum = signum


def _raise_graceful_termination(signum: int, _frame: Any) -> None:
    raise GracefulTermination(signum)


def main() -> int:
    contract_path = os.environ.get("ROLL_CONTRACT_PATH")
    manifest_path = os.environ.get("HARBOR_IMAGE_MANIFEST")
    if not contract_path:
        raise RuntimeError("ROLL_CONTRACT_PATH is required")
    if not manifest_path:
        raise RuntimeError("HARBOR_IMAGE_MANIFEST is required")

    contract = read_json(contract_path)
    rollout_id = str(contract.get("rollout_id") or os.environ.get("ROLL_ID") or "rollout")
    meta_dir = Path(os.getenv("HARBOR_IMAGE_CACHE_META", "/var/lib/roll-harbor-image-cache"))
    pull_timeout = float(os.getenv("HARBOR_IMAGE_PULL_TIMEOUT_S", "900"))
    metrics: dict[str, Any] = {"runner": "image_cache_runner", "rollout_id": rollout_id, "images": []}

    manifest = load_manifest(Path(manifest_path))
    key, entry = manifest_lookup(manifest, contract)
    metrics["manifest_key"] = key
    metrics["task_id"] = entry.get("task_id")

    signal.signal(signal.SIGTERM, _raise_graceful_termination)
    signal.signal(signal.SIGINT, _raise_graceful_termination)
    try:
        for img in entry.get("remote_images") or []:
            metrics["images"].append(ensure_image(img, meta_dir=meta_dir, rollout_id=rollout_id, pull_timeout=pull_timeout))
        append_event(meta_dir, {"event": "prepared", **metrics})
        rc = delegate_runner()
        metrics["delegate_returncode"] = rc
        result_path = os.environ.get("ROLL_RESULT_PATH")
        if rc != 0 and (not result_path or not Path(result_path).exists()):
            write_result("failed", None, "delegate_runner_failed", metrics)
        return rc
    except GracefulTermination as exc:
        metrics["signal"] = exc.signum
        append_event(meta_dir, {"event": "terminated", **metrics})
        result_path = os.environ.get("ROLL_RESULT_PATH")
        if not result_path or not Path(result_path).exists():
            write_result("cancelled", 0.0, "terminated", metrics)
        return 128 + exc.signum
    except Exception as exc:
        metrics["error"] = str(exc)
        append_event(meta_dir, {"event": "failed", **metrics})
        write_result("failed", None, type(exc).__name__, metrics)
        return 0
    finally:
        try:
            release_images(entry, meta_dir=meta_dir, rollout_id=rollout_id)
        except Exception as exc:
            append_event(meta_dir, {"event": "release_failed", "rollout_id": rollout_id, "error": str(exc)})


if __name__ == "__main__":
    raise SystemExit(main())
