"""Build/publish TMax Harbor task images and write image_cache_runner manifest.

TMax-15K-Harbor tasks do not declare [environment].docker_image.  This helper
builds each task's environment/Dockerfile locally, pushes it to a private
registry, creates a staged task directory with docker_image injected into
task.toml, and writes a manifest compatible with image_cache_runner.py.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


_PRUNE_LOCK = threading.Lock()


def run(cmd: list[str], *, timeout: float | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"command failed rc={proc.returncode}: {' '.join(cmd)}\n"
            f"stdout={proc.stdout[-4000:]}\nstderr={proc.stderr[-4000:]}"
        )
    return proc


def docker(*args: str, timeout: float | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return run(["docker", *args], timeout=timeout, check=check)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(path: Path) -> str:
    h = hashlib.sha256()
    for item in sorted(x for x in path.rglob("*") if x.is_file()):
        rel = item.relative_to(path).as_posix()
        h.update(rel.encode())
        h.update(b"\0")
        h.update(sha256_file(item).encode())
        h.update(b"\0")
    return h.hexdigest()


def slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9._/-]+", "-", value)
    value = re.sub(r"-+", "-", value)
    return value.strip("-")


def repo_from_ref(ref: str) -> str:
    slash = ref.rfind("/")
    colon = ref.rfind(":")
    if colon > slash:
        return ref[:colon]
    return ref


def image_exists(ref: str) -> bool:
    return docker("image", "inspect", ref, check=False).returncode == 0


def parse_bytes(value: str) -> int:
    raw = value.strip()
    if not raw:
        return 0
    units = {
        "b": 1,
        "k": 1024,
        "kb": 1024,
        "m": 1024**2,
        "mb": 1024**2,
        "g": 1024**3,
        "gb": 1024**3,
        "t": 1024**4,
        "tb": 1024**4,
    }
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)", raw)
    if not match:
        raise ValueError(f"invalid byte value: {value!r}")
    number = float(match.group(1))
    unit = match.group(2).lower() or "b"
    if unit not in units:
        raise ValueError(f"invalid byte unit in {value!r}")
    return int(number * units[unit])


def docker_root_free_bytes(path: str) -> int:
    return int(shutil.disk_usage(path).free)


def docker_image_rm(ref: str) -> None:
    if image_exists(ref):
        proc = docker("image", "rm", ref, check=False)
        if proc.returncode != 0:
            print(f"warning: failed to remove image {ref}: {proc.stderr.strip()}", file=sys.stderr)


def cleanup_refs(refs: list[str], *, reason: str) -> None:
    seen: set[str] = set()
    for ref in refs:
        if not ref or ref in seen:
            continue
        seen.add(ref)
        print(f"cleanup[{reason}]: docker image rm {ref}")
        docker_image_rm(ref)


def maybe_prune_docker_cache(args: argparse.Namespace, *, reason: str) -> None:
    with _PRUNE_LOCK:
        min_free = parse_bytes(args.cleanup_min_free)
        if min_free <= 0:
            return
        free = docker_root_free_bytes(args.docker_root)
        if free >= min_free:
            return
        print(
            f"cleanup[{reason}]: docker root free bytes {free} below watermark {min_free}; pruning Docker cache",
            file=sys.stderr,
        )
        docker("image", "prune", "-f", check=False)
        if args.cleanup_builder_cache:
            docker("builder", "prune", "-a", "-f", check=False)
        if args.cleanup_system_cache:
            docker("system", "prune", "-f", check=False)


def repo_digest(ref: str) -> str:
    repo = repo_from_ref(ref)
    proc = docker("image", "inspect", ref, "--format", "{{json .RepoDigests}}")
    values = json.loads(proc.stdout.strip())
    if not values:
        raise RuntimeError(f"image has no RepoDigests after push: {ref}")
    for value in values:
        item = str(value)
        if "@" not in item:
            continue
        digest_repo, digest = item.split("@", 1)
        if digest_repo == repo:
            return digest
    if len(values) == 1 and "@" in str(values[0]):
        return str(values[0]).split("@", 1)[1]
    raise RuntimeError(f"image has no RepoDigest for {repo}: {values}")


def read_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def memory_string(env: dict[str, Any]) -> str | None:
    if env.get("memory"):
        return str(env["memory"])
    if env.get("memory_mb") is not None:
        return f"{int(env['memory_mb'])}M"
    return None


def task_names_from_file(path: Path) -> list[str]:
    names: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        names.append(Path(line).name)
    return names


def iter_tasks(root: Path, names: list[str], limit: int | None) -> list[Path]:
    if names:
        unique_names = list(dict.fromkeys(names))
        tasks = [root / name for name in unique_names]
    else:
        tasks = sorted(p for p in root.iterdir() if p.is_dir() and (p / "task.toml").exists())
    if limit is not None:
        tasks = tasks[:limit]
    return tasks


def local_ref(args: argparse.Namespace, task_name: str, content_hash: str) -> str:
    return f"{args.local_namespace.strip('/')}/{slug(task_name)}:{args.tag_prefix}-{content_hash[:12]}"


def remote_ref(args: argparse.Namespace, task_name: str, content_hash: str) -> str:
    return (
        f"{args.registry.rstrip('/')}/{args.namespace.strip('/')}/{args.version}/"
        f"{slug(task_name)}:{args.tag_prefix}-{content_hash[:12]}"
    )


def inject_docker_image(task_toml_text: str, image: str) -> str:
    lines = task_toml_text.splitlines()
    out: list[str] = []
    in_environment = False
    saw_environment = False
    wrote_image = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if in_environment and not wrote_image:
                out.append(f'docker_image = "{image}"')
                wrote_image = True
            in_environment = stripped == "[environment]"
            saw_environment = saw_environment or in_environment
        if in_environment and stripped.startswith("docker_image"):
            if not wrote_image:
                out.append(f'docker_image = "{image}"')
                wrote_image = True
            continue
        out.append(line)

    if in_environment and not wrote_image:
        out.append(f'docker_image = "{image}"')
        wrote_image = True
    if not saw_environment:
        out.extend(["", "[environment]", f'docker_image = "{image}"'])
    return "\n".join(out).rstrip() + "\n"


def stage_task(task_dir: Path, staged_root: Path, image: str, *, force: bool) -> Path:
    target = staged_root / task_dir.name
    if target.exists():
        if not force:
            raise FileExistsError(f"staged task exists, use --force-stage to overwrite: {target}")
        shutil.rmtree(target)
    shutil.copytree(task_dir, target, symlinks=True)
    task_toml = target / "task.toml"
    task_toml.write_text(inject_docker_image(task_toml.read_text(encoding="utf-8"), image), encoding="utf-8")
    return target


def build_image(task_dir: Path, image: str, timeout_s: float) -> None:
    dockerfile = task_dir / "environment" / "Dockerfile"
    context = task_dir / "environment"
    if not dockerfile.exists():
        raise FileNotFoundError(dockerfile)
    docker("build", "-f", str(dockerfile), "-t", image, str(context), timeout=timeout_s)


def publish_one(args: argparse.Namespace, task_dir: Path) -> dict[str, Any]:
    task_name = task_dir.name
    task_toml = task_dir / "task.toml"
    data = read_toml(task_toml)
    env = data.get("environment") if isinstance(data.get("environment"), dict) else {}
    agent = data.get("agent") if isinstance(data.get("agent"), dict) else {}
    verifier = data.get("verifier") if isinstance(data.get("verifier"), dict) else {}
    content_hash = sha256_tree(task_dir)
    local = local_ref(args, task_name, content_hash)
    remote = remote_ref(args, task_name, content_hash)
    staged_task = stage_task(task_dir, args.staged_task_root, local, force=args.force_stage)

    if not args.no_build:
        build_image(staged_task, local, args.build_timeout_s)
    elif not image_exists(local):
        raise RuntimeError(f"--no-build was set but local image is missing: {local}")

    if not args.no_push:
        docker("tag", local, remote)
        docker("push", remote)
        digest = repo_digest(remote)
    else:
        digest = "sha256:dryrun"

    entry = {
        "manifest_key": f"{args.dataset}/{task_name}",
        "dataset": args.dataset,
        "task_id": task_name,
        "task_name": task_name,
        "task_path_rel": task_name,
        "task_toml_sha256": sha256_file(staged_task / "task.toml"),
        "task_tree_sha256": content_hash,
        "source_task_path": str(task_dir),
        "staged_task_path": str(staged_task),
        "sandbox": {
            "environment_type": "docker",
            "docker_image": local,
            "build_timeout_sec": env.get("build_timeout_sec"),
            "cpus": env.get("cpus"),
            "memory": memory_string(env),
            "memory_mb": env.get("memory_mb"),
            "storage": env.get("storage"),
            "allow_internet": env.get("allow_internet"),
        },
        "timeouts": {
            "agent_timeout_sec": agent.get("timeout_sec"),
            "verifier_timeout_sec": verifier.get("timeout_sec"),
        },
        "remote_images": [
            {
                "name": remote,
                "digest": digest,
                "local_tag": local,
                "source_declared_image": local,
                "prepare_mode": "build" if not args.no_build else "none",
                "required": True,
            }
        ],
    }
    return entry


def expected_task_refs(args: argparse.Namespace, task_dir: Path) -> list[str]:
    content_hash = sha256_tree(task_dir)
    local = local_ref(args, task_dir.name, content_hash)
    remote = remote_ref(args, task_dir.name, content_hash)
    return [remote, local, f"{repo_from_ref(remote)}@sha256:dryrun"]


def publish_one_with_cleanup(args: argparse.Namespace, task_dir: Path) -> dict[str, Any]:
    entry: dict[str, Any] | None = None
    try:
        print(f"start {task_dir.name}")
        entry = publish_one(args, task_dir)
        img = entry["remote_images"][0]
        print(f"published {entry['task_name']} -> {img['name']} {img['digest']}")
        if args.cleanup_after_push:
            cleanup_refs(
                [
                    str(img.get("local_tag") or ""),
                    str(img.get("name") or ""),
                    f"{repo_from_ref(str(img.get('name') or ''))}@{img.get('digest')}",
                ],
                reason="after-push",
            )
        maybe_prune_docker_cache(args, reason="after-push")
        return entry
    except Exception:
        if args.cleanup_on_failure:
            if entry is not None:
                img = entry["remote_images"][0]
                cleanup_refs([str(img.get("local_tag") or ""), str(img.get("name") or "")], reason="failure")
            else:
                cleanup_refs(expected_task_refs(args, task_dir), reason="failure")
            maybe_prune_docker_cache(args, reason="failure")
        raise


def publish_tasks(args: argparse.Namespace, tasks: list[Path], output_file: Any) -> None:
    if args.jobs <= 1:
        for task_dir in tasks:
            entry = publish_one_with_cleanup(args, task_dir)
            output_file.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
            output_file.flush()
        return

    pending: set[concurrent.futures.Future[dict[str, Any]]] = set()
    task_iter = iter(tasks)
    completed = 0
    first_error: BaseException | None = None

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
        for _ in range(args.jobs):
            try:
                task_dir = next(task_iter)
            except StopIteration:
                break
            pending.add(executor.submit(publish_one_with_cleanup, args, task_dir))

        while pending:
            done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                try:
                    entry = future.result()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
                    continue
                completed += 1
                output_file.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
                output_file.flush()
                print(f"manifest_written {entry['task_name']} completed={completed}/{len(tasks)}")
                if first_error is not None:
                    continue
                try:
                    task_dir = next(task_iter)
                except StopIteration:
                    continue
                pending.add(executor.submit(publish_one_with_cleanup, args, task_dir))

    if first_error is not None:
        raise first_error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-root", required=True, type=Path)
    parser.add_argument("--staged-task-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--namespace", default="tmax")
    parser.add_argument("--version", default="harbor")
    parser.add_argument("--dataset", default="tmax-harbor")
    parser.add_argument("--local-namespace", default="tmax-local")
    parser.add_argument("--tag-prefix", default="tmax")
    parser.add_argument("--task", action="append", default=[])
    parser.add_argument("--task-list", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--jobs", type=int, default=1, help="Number of TMax tasks to build/push concurrently.")
    parser.add_argument("--force-stage", action="store_true")
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--build-timeout-s", type=float, default=3600.0)
    parser.add_argument("--cleanup-after-push", action="store_true")
    parser.add_argument("--cleanup-on-failure", action="store_true")
    parser.add_argument("--cleanup-min-free", default="0")
    parser.add_argument("--docker-root", default="/var/lib/docker")
    parser.add_argument("--cleanup-builder-cache", action="store_true")
    parser.add_argument("--cleanup-system-cache", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.task_root = args.task_root.resolve()
    args.staged_task_root = args.staged_task_root.resolve()
    names = list(args.task)
    if args.task_list:
        names.extend(task_names_from_file(args.task_list))
    tasks = iter_tasks(args.task_root, names, args.limit)
    if args.jobs < 1:
        raise ValueError("--jobs must be >= 1")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.staged_task_root.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"

    with args.output.open(mode, encoding="utf-8") as f:
        publish_tasks(args, tasks, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
