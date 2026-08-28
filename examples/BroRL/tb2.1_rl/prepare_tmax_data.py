#!/usr/bin/env python3
"""Prepare BroRL prompt jsonl from staged TMax Harbor tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


INSTRUCTION_FILES = ("instruction.md", "instructions.md", "prompt.md")


def read_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def read_instruction(task_dir: Path) -> str:
    for name in INSTRUCTION_FILES:
        path = task_dir / name
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
    raise FileNotFoundError(f"missing non-empty instruction file in {task_dir}")


def task_dirs(root: Path, include: list[str], exclude: set[str], limit: int | None) -> list[Path]:
    if include:
        items = [root / name for name in include]
    else:
        items = sorted(p for p in root.iterdir() if p.is_dir() and (p / "task.toml").exists())
    selected = [p for p in items if p.name not in exclude]
    if limit is not None:
        selected = selected[:limit]
    return selected


def memory_string(env: dict[str, Any]) -> str | None:
    if env.get("memory"):
        return str(env["memory"])
    if env.get("memory_mb") is not None:
        return f"{int(env['memory_mb'])}M"
    return None


def metadata_for_task(args: argparse.Namespace, task_dir: Path) -> dict[str, Any]:
    task_toml = task_dir / "task.toml"
    data = read_toml(task_toml)
    env = data.get("environment") if isinstance(data.get("environment"), dict) else {}
    agent = data.get("agent") if isinstance(data.get("agent"), dict) else {}
    verifier = data.get("verifier") if isinstance(data.get("verifier"), dict) else {}
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    docker_image = env.get("docker_image")
    if not docker_image:
        raise ValueError(f"{task_toml} lacks [environment].docker_image; use build_tmax_image_manifest.py staged root")

    rel = task_dir.relative_to(args.tasks_dir)
    task_name = rel.as_posix()
    if "/" in task_name:
        raise ValueError(f"nested task paths are not supported by ROLL manifest keys: {task_name}")

    roll_task_path = Path(args.roll_task_root) / rel
    return {
        "task_id": task_name,
        "instance_id": task_name,
        "task_name": task_name,
        "dataset": args.dataset,
        "data_source": args.dataset,
        "benchmark": "tmax",
        "benchmark_version": "harbor",
        "task_format": "harbor_tmax",
        "harness": "harbor",
        "agent": args.agent,
        "model": args.model,
        "environment_type": args.environment_type,
        "task_path": roll_task_path.as_posix(),
        "local_task_path": task_dir.as_posix(),
        "task_ref": f"{args.dataset}/{task_name}",
        "image_manifest_key": f"{args.dataset}/{task_name}",
        "tmax_metadata": metadata,
        "sandbox": {
            "environment_type": args.environment_type,
            "docker_image": str(docker_image),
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
        "model_info": {
            "name": args.model,
            "max_input_tokens": args.max_input_tokens,
            "max_output_tokens": args.max_output_tokens,
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
        },
        "runtime": {
            "roll_harbor_server": "ROLL_harbor_server_docker_enhence",
            "image_manifest_lookup": ["image_manifest_key", "dataset/task_name", "task_name"],
        },
    }


def build_row(args: argparse.Namespace, task_dir: Path) -> dict[str, Any]:
    task_name = task_dir.name
    return {
        "prompt": read_instruction(task_dir),
        "label": "",
        "metadata": metadata_for_task(args, task_dir),
        "task_id": task_name,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-dir", required=True, type=Path)
    parser.add_argument("--roll-task-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", default="tmax-harbor")
    parser.add_argument("--agent", default="terminus-2")
    parser.add_argument("--model", default="openai/qwen3.5-27b")
    parser.add_argument("--environment-type", default="docker")
    parser.add_argument("--max-input-tokens", type=int, default=39936)
    parser.add_argument("--max-output-tokens", type=int, default=8192)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--include-task", action="append", default=[])
    parser.add_argument("--exclude-task", action="append", default=[])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.tasks_dir = args.tasks_dir.resolve()
    if not args.tasks_dir.exists():
        raise FileNotFoundError(args.tasks_dir)

    rows = []
    for task_dir in task_dirs(args.tasks_dir, args.include_task, set(args.exclude_task), args.limit):
        rows.append(build_row(args, task_dir.resolve()))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    print(json.dumps({"output": str(args.output), "num_tasks": len(rows)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
