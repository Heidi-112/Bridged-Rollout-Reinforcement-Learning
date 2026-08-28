#!/usr/bin/env python3
"""Check TB2.1 jsonl compatibility with ROLL_harbor_server_docker_enhence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


REQUIRED_ROLL_FILES = (
    "server.py",
    "run_harbor_task.py",
    "image_cache_runner.py",
    "tools/build_tb21_image_manifest.py",
)
REPO_ROOT = Path(__file__).resolve().parents[3]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    for entry in load_jsonl(path):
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
    return entries


def lookup_candidates(row: dict[str, Any]) -> list[str]:
    md = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    return [
        str(x)
        for x in (
            md.get("image_manifest_key"),
            f"{md.get('dataset')}/{md.get('task_name')}" if md.get("dataset") and md.get("task_name") else None,
            f"{md.get('dataset')}/{row.get('task_id')}" if md.get("dataset") and row.get("task_id") else None,
            md.get("task_name"),
            row.get("task_id"),
            Path(str(md.get("task_path"))).name if md.get("task_path") else None,
        )
        if x
    ]


def runtime_dataset_task_key(row: dict[str, Any]) -> str | None:
    md = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    dataset = md.get("dataset")
    task_name = md.get("task_name")
    if dataset and task_name:
        return f"{dataset}/{task_name}"
    return None


def valid_sha256_digest(value: str) -> bool:
    prefix = "sha256:"
    if not value.startswith(prefix):
        return False
    digest = value[len(prefix) :]
    if len(digest) != 64:
        return False
    return all(c in "0123456789abcdefABCDEF" for c in digest)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-data", required=True, type=Path)
    parser.add_argument("--image-manifest", required=True, type=Path)
    parser.add_argument(
        "--roll-server-dir",
        type=Path,
        default=REPO_ROOT / "examples/ROLL_harbor_server_docker_enhence",
    )
    parser.add_argument("--max-errors", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    problems: list[str] = []
    for rel in REQUIRED_ROLL_FILES:
        path = args.roll_server_dir / rel
        if not path.exists():
            problems.append(f"ROLL docker_enhance file missing: {path}")

    rows = load_jsonl(args.prompt_data)
    manifest = load_manifest(args.image_manifest)
    matched = 0
    for idx, row in enumerate(rows, 1):
        md = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        runtime_key = runtime_dataset_task_key(row)
        if not runtime_key:
            problems.append(f"row {idx}: metadata.dataset and metadata.task_name are required for runtime manifest lookup")
        elif runtime_key not in manifest:
            problems.append(f"row {idx}: runtime dataset/task_name key would miss manifest: {runtime_key}")
        key = next((candidate for candidate in lookup_candidates(row) if candidate in manifest), None)
        if not key:
            problems.append(f"row {idx}: docker_enhance manifest lookup would miss: {lookup_candidates(row)}")
            continue
        matched += 1
        entry = manifest[key]
        image = (entry.get("remote_images") or [{}])[0]
        if image.get("local_tag") != (md.get("sandbox") or {}).get("docker_image"):
            problems.append(f"row {idx}: manifest local_tag does not match task docker_image for key={key}")
        if not valid_sha256_digest(str(image.get("digest") or "")):
            problems.append(f"row {idx}: manifest digest invalid for key={key}")
        if len(problems) >= args.max_errors:
            break

    report = {
        "roll_server_dir": str(args.roll_server_dir),
        "prompt_rows": len(rows),
        "manifest_entries_indexed": len(manifest),
        "matched_rows": matched,
        "ok": not problems,
        "problems": problems[: args.max_errors],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise
