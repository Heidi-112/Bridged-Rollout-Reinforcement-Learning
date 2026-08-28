#!/usr/bin/env bash
set -euo pipefail

MANIFEST="${HARBOR_IMAGE_MANIFEST:?set HARBOR_IMAGE_MANIFEST=/path/to/terminal_bench_2_1.jsonl}"
DRY_RUN="${DRY_RUN:-0}"
CLEAN_DANGLING_IMAGES="${CLEAN_DANGLING_IMAGES:-0}"
CLEAN_BUILDER_CACHE="${CLEAN_BUILDER_CACHE:-0}"
CLEAN_SYSTEM_CACHE="${CLEAN_SYSTEM_CACHE:-0}"
CLEAN_SYSTEM_UNTIL="${CLEAN_SYSTEM_UNTIL:-}"

python3 - "$MANIFEST" "$DRY_RUN" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
dry_run = sys.argv[2] == "1"
images = []


def repo_from_ref(ref: str) -> str:
    slash = ref.rfind("/")
    colon = ref.rfind(":")
    if colon > slash:
        return ref[:colon]
    return ref


def add_ref(ref: str | None, seen: set[str]) -> None:
    if not ref:
        return
    ref = str(ref)
    if ref not in seen:
        seen.add(ref)
        images.append(ref)


seen: set[str] = set()
with manifest.open("r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        entry = json.loads(line)
        for img in entry.get("remote_images") or []:
            local_tag = str(img.get("local_tag") or "")
            name = str(img.get("name") or "")
            digest = str(img.get("digest") or "")
            digest_ref = f"{repo_from_ref(name)}@{digest}" if name and digest else ""
            for ref in (local_tag, name, digest_ref):
                add_ref(ref, seen)

for ref in images:
    print(("would remove " if dry_run else "removing ") + ref)
    if not dry_run:
        subprocess.run(["docker", "image", "rm", ref], check=False)
PY

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "dry-run mode: skip docker prune commands"
  docker system df
  exit 0
fi

if [[ "${CLEAN_DANGLING_IMAGES}" == "1" ]]; then
  docker image prune -f
fi

if [[ "${CLEAN_BUILDER_CACHE}" == "1" ]]; then
  docker builder prune -a -f
fi

if [[ "${CLEAN_SYSTEM_CACHE}" == "1" ]]; then
  cmd=(docker system prune -f)
  if [[ -n "${CLEAN_SYSTEM_UNTIL}" ]]; then
    cmd+=(--filter "until=${CLEAN_SYSTEM_UNTIL}")
  fi
  "${cmd[@]}"
fi

docker system df
