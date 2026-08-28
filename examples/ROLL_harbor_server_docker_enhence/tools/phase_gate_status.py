#!/usr/bin/env python3
"""Inspect or validate ROLL Harbor phase gate configuration."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from roll_harbor_phase_gate.file_semaphore import (  # noqa: E402
    PhaseGateError,
    load_phase_gate_config,
    snapshot_phase_gate,
    validate_phase_gate_runtime_config,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", default="agent_setup", choices=["agent_setup"])
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="validate timeout relationships and gate paths",
    )
    return parser


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def render_text(snapshot: Mapping[str, Any]) -> str:
    lines = [
        f"scope={snapshot['scope']}",
        f"limit={snapshot['limit']}",
        f"occupied={snapshot['occupied']}",
        f"free={snapshot['free']}",
    ]
    for slot in snapshot.get("slots", []):
        if not slot.get("occupied"):
            continue
        holder = slot.get("holder") or {}
        lines.append(
            "slot={slot} owner={owner} pid={pid} acquired_at={acquired_at}".format(
                slot=slot.get("slot"),
                owner=holder.get("owner_id", "unknown"),
                pid=holder.get("pid", "unknown"),
                acquired_at=holder.get("acquired_at", "unknown"),
            )
        )
    return "\n".join(lines)


def main() -> int:
    args = build_parser().parse_args()
    try:
        config = load_phase_gate_config(args.scope)
        if args.check_config:
            validate_phase_gate_runtime_config(
                config,
                agent_setup_timeout_s=_env_float(
                    "ROLL_HARBOR_AGENT_SETUP_TIMEOUT_S", 4320.0
                ),
                tool_install_exec_timeout_s=_env_float(
                    "ROLL_HARBOR_TOOL_INSTALL_EXEC_TIMEOUT_S", 600.0
                ),
                tool_install_budget_s=_env_float(
                    "ROLL_HARBOR_TOOL_INSTALL_BUDGET_S", 900.0
                ),
            )
        snapshot = snapshot_phase_gate(args.scope)
    except (PhaseGateError, ValueError, OSError) as exc:
        print(f"phase gate configuration error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(render_text(snapshot))
        if args.check_config:
            print("config=valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
