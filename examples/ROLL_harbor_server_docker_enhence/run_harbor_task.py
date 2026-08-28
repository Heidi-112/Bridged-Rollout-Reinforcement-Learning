"""Default real Harbor runner for ROLL_harbor_server.

This script is intentionally a small subprocess runner.  It lets the HTTP
protocol server stay dependency-light while still giving a fresh CPU machine a
concrete Harbor execution path after `install_runtime.sh`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


PROJECT_ROOT = Path(__file__).resolve().parent
GATED_TERMINUS2_SPEC = "roll_harbor_phase_gate.gated_terminus2:GatedTerminus2"
PUBLISHED_HARBOR_EXCEPTION_KINDS = frozenset(
    {
        "AgentTimeoutError",
        "VerifierTimeoutError",
        "RewardFileNotFoundError",
    }
)
_EXCEPTION_MESSAGE_MAX_CHARS = 2000
_BEARER_SECRET_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_ASSIGNMENT_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|authorization|password|secret|token)\s*([:=])\s*([^\s,;]+)"
)


def read_json_env(name: str) -> dict[str, Any]:
    path = os.environ.get(name)
    if not path:
        raise RuntimeError(f"{name} is required")
    return json.loads(Path(path).read_text())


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
        )
    )


def first_reward(rewards: dict[str, Any] | None) -> float | None:
    if not rewards:
        return None
    for key in ("reward", "score", "pass", "passed", "terminal_bench"):
        if key in rewards:
            return float(rewards[key])
    return float(next(iter(rewards.values())))


def env_bool(name: str, *, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def docker_image_exists(ref: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", ref], stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode == 0


def task_docker_image(task_path: str | Path) -> str | None:
    task_toml = Path(task_path) / "task.toml"
    if not task_toml.exists():
        return None
    data = tomllib.loads(task_toml.read_text(encoding="utf-8"))
    env = data.get("environment") if isinstance(data.get("environment"), dict) else {}
    image = env.get("docker_image")
    return str(image) if image else None


def enforce_no_build_fallback(task_path: str | None, metrics: dict[str, Any]) -> bool:
    if not env_bool("HARBOR_IMAGE_DISABLE_BUILD_FALLBACK", default=False):
        return True
    if not task_path:
        metrics["build_fallback_disabled"] = True
        metrics["build_fallback_check"] = "failed_no_task_path"
        write_result("failed", None, "task_path_required_when_build_fallback_disabled", metrics)
        return False
    image = task_docker_image(task_path)
    metrics["build_fallback_disabled"] = True
    metrics["declared_docker_image"] = image
    if not image:
        write_result("failed", None, "docker_image_missing_in_task_toml", metrics)
        return False
    if not docker_image_exists(image):
        write_result("failed", None, "docker_image_missing_build_fallback_disabled", metrics)
        return False
    metrics["build_fallback_check"] = "declared_image_present"
    return True


def trace_dir_for(output_dir: Path, trial_name: str, *, task_path_mode: bool) -> Path:
    return output_dir / trial_name if task_path_mode else output_dir / f"{trial_name}_runner_trace"


def write_trace_json(trace_dir: Path, name: str, data: dict[str, Any]) -> Path:
    trace_dir.mkdir(parents=True, exist_ok=True)
    path = trace_dir / name
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_trace_text(trace_dir: Path, name: str, value: str | bytes | None) -> Path:
    trace_dir.mkdir(parents=True, exist_ok=True)
    text = to_text(value)
    path = trace_dir / name
    path.write_text(text, encoding="utf-8")
    return path


def to_text(value: str | bytes | None) -> str:
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value or ""


def positive_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out > 0 else None


def timeout_policy(contract: dict[str, Any]) -> dict[str, Any]:
    policy = contract.get("timeout_policy")
    return policy if isinstance(policy, dict) else {}


def total_timeout_s(contract: dict[str, Any], params: dict[str, Any]) -> float:
    policy = timeout_policy(contract)
    return positive_float(policy.get("total_timeout_s")) or positive_float(contract.get("timeout_s")) or positive_float(params.get("timeout_s")) or 1800.0


def phase_timeout(policy: dict[str, Any], key: str) -> float | None:
    return positive_float(policy.get(key))


def env_positive_float(name: str, default: float | None = None) -> float | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number, got {raw!r}") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be > 0")
    return value


def agent_setup_gate_enabled() -> bool:
    raw = os.environ.get("ROLL_HARBOR_AGENT_SETUP_MAX_CONCURRENT", "0")
    try:
        limit = int(raw)
    except ValueError as exc:
        raise RuntimeError(
            "ROLL_HARBOR_AGENT_SETUP_MAX_CONCURRENT must be an integer"
        ) from exc
    if limit < 0:
        raise RuntimeError("ROLL_HARBOR_AGENT_SETUP_MAX_CONCURRENT must be >= 0")
    return limit > 0


def resolve_effective_agent_spec(logical_agent: str) -> str:
    if logical_agent == "terminus-2" and agent_setup_gate_enabled():
        return GATED_TERMINUS2_SPEC
    return logical_agent


def resolve_agent_setup_timeout_s(policy: dict[str, Any]) -> float | None:
    contract_value = phase_timeout(policy, "agent_setup_timeout_s")
    if contract_value is not None:
        return contract_value
    return env_positive_float("ROLL_HARBOR_AGENT_SETUP_TIMEOUT_S")


def build_harbor_child_env(project_root: Path = PROJECT_ROOT) -> dict[str, str]:
    env = dict(os.environ)
    current = env.get("PYTHONPATH", "")
    entries = [str(project_root)]
    if current:
        entries.extend(item for item in current.split(os.pathsep) if item)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(entries))
    return env


def validate_harbor_args(args: Sequence[Any]) -> None:
    protected = {"--agent", "--agent-setup-timeout", "--env", "--environment-type"}
    for raw in args:
        value = str(raw)
        option = value.split("=", 1)[0]
        if option in protected:
            raise RuntimeError(
                f"rollout_params.harbor_args must not override managed option {option}"
            )


def _redact_assignment(value: str) -> str:
    if "=" not in value:
        return value
    key, assignment_value = value.split("=", 1)
    normalized = key.strip().lower().replace("-", "_")
    if (
        normalized.endswith("api_key")
        or normalized.endswith("token")
        or normalized.endswith("secret")
        or normalized.endswith("authorization")
        or normalized == "session_id"
        or normalized == "llm_kwargs"
    ):
        return f"{key}=<redacted>"
    return f"{key}={assignment_value}"


def redact_harbor_command(cmd: Sequence[Any]) -> list[str]:
    redacted: list[str] = []
    redact_next = False
    assignment_next = False
    sensitive_options = {"--api-key", "--agent-api-key"}
    assignment_options = {"--ae", "--agent-kwarg"}
    for raw in cmd:
        value = str(raw)
        if redact_next:
            redacted.append("<redacted>")
            redact_next = False
            continue
        if assignment_next:
            redacted.append(_redact_assignment(value))
            assignment_next = False
            continue
        redacted.append(value)
        if value in sensitive_options:
            redact_next = True
        elif value in assignment_options:
            assignment_next = True
    return redacted


def redact_exception_message(value: Any, *, sensitive_values: Sequence[Any] = ()) -> str:
    """Return a bounded diagnostic message without known credentials."""

    text = str(value or "")
    for raw in sensitive_values:
        secret = str(raw or "")
        if len(secret) >= 4:
            text = text.replace(secret, "<redacted>")
    text = _BEARER_SECRET_RE.sub("Bearer <redacted>", text)
    text = _ASSIGNMENT_SECRET_RE.sub(
        lambda match: f"{match.group(1)}{match.group(2)}<redacted>",
        text,
    )
    return text[:_EXCEPTION_MESSAGE_MAX_CHARS]


def harbor_exception_contract(
    data: dict[str, Any], *, sensitive_values: Sequence[Any] = ()
) -> tuple[str, dict[str, Any]]:
    """Map Harbor's structured exception into the public ROLL contract."""

    info = data.get("exception_info")
    if isinstance(info, dict):
        raw_type = str(info.get("exception_type") or "").strip()
        raw_message = info.get("exception_message")
    else:
        raw_type = ""
        raw_message = info

    error_kind = raw_type if raw_type in PUBLISHED_HARBOR_EXCEPTION_KINDS else "harbor_exception"
    details = {
        "type": raw_type[:256] or None,
        "message": redact_exception_message(raw_message, sensitive_values=sensitive_values),
        "published_error_kind": error_kind,
    }
    return error_kind, details


def gate_metrics(agent_setup_timeout_s: float | None) -> dict[str, Any]:
    return {
        "agent_setup_gate_limit": int(
            os.environ.get("ROLL_HARBOR_AGENT_SETUP_MAX_CONCURRENT", "0")
        ),
        "agent_setup_gate_wait_timeout_s": env_positive_float(
            "ROLL_HARBOR_AGENT_SETUP_GATE_WAIT_TIMEOUT_S", 3300.0
        ),
        "agent_setup_timeout_s": agent_setup_timeout_s,
        "tool_install_exec_timeout_s": env_positive_float(
            "ROLL_HARBOR_TOOL_INSTALL_EXEC_TIMEOUT_S", 600.0
        ),
        "tool_install_budget_s": env_positive_float(
            "ROLL_HARBOR_TOOL_INSTALL_BUDGET_S", 900.0
        ),
    }


def validate_gate_runtime_config(agent_setup_timeout_s: float | None) -> None:
    if not agent_setup_gate_enabled():
        return
    if agent_setup_timeout_s is None:
        raise RuntimeError(
            "ROLL_HARBOR_AGENT_SETUP_TIMEOUT_S is required when the setup gate is enabled"
        )
    from roll_harbor_phase_gate.file_semaphore import (
        load_phase_gate_config,
        validate_phase_gate_runtime_config,
    )

    metrics = gate_metrics(agent_setup_timeout_s)
    validate_phase_gate_runtime_config(
        load_phase_gate_config("agent_setup"),
        agent_setup_timeout_s=agent_setup_timeout_s,
        tool_install_exec_timeout_s=float(metrics["tool_install_exec_timeout_s"]),
        tool_install_budget_s=float(metrics["tool_install_budget_s"]),
    )


def harbor_delete_args(extra_args: Any) -> list[str]:
    if isinstance(extra_args, list) and any(str(x) in {"--delete", "--no-delete"} for x in extra_args):
        return []
    # BroRL sync: preserve prebuilt Harbor task images across RL rollouts by
    # default.  Harbor's normal delete path runs `docker compose down --rmi
    # local`, which removes locally-built hb__<task> images after each trial.
    return ["--no-delete"] if env_bool("ROLL_HARBOR_NO_DELETE", default=True) else []


def find_latest_result(root: Path) -> Path | None:
    candidates = sorted(root.rglob("result.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def find_trial_result(root: Path, trial_name: str) -> Path | None:
    trial_dir = root / trial_name
    for name in ("result.json", "results.json"):
        path = trial_dir / name
        if path.exists():
            return path
    return None


def find_latest_json(root: Path, name: str) -> Path | None:
    candidates = sorted(root.rglob(name), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def summarize_job_result(path: Path) -> tuple[str, float | None, dict[str, Any]]:
    data = json.loads(path.read_text())
    trial_results = data.get("trial_results") if isinstance(data, dict) else None
    metrics: dict[str, Any] = {"harbor_job_result_path": str(path)}
    if not isinstance(trial_results, list) or not trial_results:
        return "failed", None, metrics
    rewards: list[float] = []
    errors = 0
    for trial in trial_results:
        if not isinstance(trial, dict):
            continue
        if trial.get("exception_info"):
            errors += 1
        verifier = trial.get("verifier_result") if isinstance(trial.get("verifier_result"), dict) else None
        reward = first_reward(verifier.get("rewards") if verifier else None)
        if reward is not None:
            rewards.append(reward)
    metrics["trial_count"] = len(trial_results)
    metrics["trial_errors"] = errors
    metrics["trial_rewards"] = rewards
    if not rewards:
        return "failed", None, metrics
    return ("completed" if errors == 0 else "failed"), sum(rewards) / len(rewards), metrics


def main() -> int:
    contract = read_json_env("ROLL_CONTRACT_PATH")
    params = contract.get("rollout_params") if isinstance(contract.get("rollout_params"), dict) else {}

    task_path = params.get("task_path") or contract.get("task_path")
    dataset = params.get("dataset") or contract.get("dataset")
    task_ref = params.get("task_ref") or contract.get("task_ref")
    task_name = params.get("task_name") or contract.get("task_name") or contract.get("task_id")
    trial_name = str(contract.get("rollout_id") or "rollout")
    logical_agent = str(params.get("agent") or "qwen-coder")
    effective_agent = resolve_effective_agent_spec(logical_agent)
    model = params.get("model") or "openai/qwen3"
    env_type = params.get("environment_type") or params.get("env") or "docker"
    policy = timeout_policy(contract)
    timeout_s = total_timeout_s(contract, params)
    agent_timeout_s = phase_timeout(policy, "agent_timeout_s")
    verifier_timeout_s = phase_timeout(policy, "verifier_timeout_s")
    agent_setup_timeout_s = resolve_agent_setup_timeout_s(policy)
    runner_grace_s = float(os.environ.get("ROLL_HARBOR_RUNNER_GRACE_S", "120"))
    output_dir = Path(params.get("output_dir") or os.environ.get("ROLL_HARBOR_OUTPUT_DIR", "./roll_harbor_runs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = trace_dir_for(output_dir, trial_name, task_path_mode=bool(task_path))

    if not task_path and not dataset and not task_ref:
        raise RuntimeError("Harbor runner requires rollout_params.task_path, dataset, or task_ref")

    extra_args = params.get("harbor_args")
    if isinstance(extra_args, list):
        validate_harbor_args(extra_args)
    if agent_setup_gate_enabled() and not task_path:
        raise RuntimeError(
            "agent setup gate currently requires rollout_params.task_path so Harbor "
            "can receive an absolute --agent-setup-timeout"
        )
    validate_gate_runtime_config(agent_setup_timeout_s)
    delete_args = harbor_delete_args(extra_args)
    preflight_metrics: dict[str, Any] = {
        "runner": "harbor_cli",
        "task_path": str(task_path) if task_path else None,
        "output_dir": str(output_dir),
        "trace_dir": str(trace_dir),
    }
    if not enforce_no_build_fallback(str(task_path) if task_path else None, preflight_metrics):
        write_trace_json(trace_dir, "preflight_failed.json", preflight_metrics)
        return 0

    if task_path:
        cmd = ["harbor", "trial", "start"]
        cmd.extend(["--path", str(task_path)])
        cmd.extend(
            [
                "--trial-name",
                trial_name,
                "--trials-dir",
                str(output_dir),
                "--agent",
                effective_agent,
                "--model",
                str(model),
                "--environment-type",
                str(env_type),
                *delete_args,
                *agent_endpoint_args(logical_agent, contract, params),
            ]
        )
        if agent_timeout_s is not None:
            cmd.extend(["--agent-timeout", str(max(1.0, agent_timeout_s))])
        elif not any(key in policy for key in ("agent_timeout_s", "verifier_timeout_s", "agent_setup_timeout_s")):
            cmd.extend(["--agent-timeout", str(max(1.0, timeout_s))])
        if verifier_timeout_s is not None:
            cmd.extend(["--verifier-timeout", str(max(1.0, verifier_timeout_s))])
        if agent_setup_timeout_s is not None:
            cmd.extend(["--agent-setup-timeout", str(max(1.0, agent_setup_timeout_s))])
    else:
        cmd = ["harbor", "run"]
        if dataset:
            cmd.extend(["--dataset", str(dataset)])
        if task_ref:
            cmd.extend(["--task", str(task_ref)])
        if task_name and dataset:
            cmd.extend(["--include-task-name", str(task_name)])
        cmd.extend(
            [
                "--job-name",
                str(contract.get("rollout_id") or "rollout"),
                "--jobs-dir",
                str(output_dir),
                "--n-concurrent",
                "1",
                "--agent",
                effective_agent,
                "--model",
                str(model),
                "--environment-type",
                str(env_type),
                "--agent-timeout-multiplier",
                "1",
                *delete_args,
                *agent_endpoint_args(logical_agent, contract, params),
            ]
        )

    if isinstance(extra_args, list):
        cmd.extend(str(x) for x in extra_args)

    subprocess_timeout_s = timeout_s + max(0.0, runner_grace_s)
    redacted_cmd = redact_harbor_command(cmd)
    phase_gate_metrics = gate_metrics(agent_setup_timeout_s)
    write_trace_json(
        trace_dir,
        "harbor_command.json",
        {
            "command": redacted_cmd,
            "timeout_policy": policy,
            "total_timeout_s": timeout_s,
            "subprocess_timeout_s": subprocess_timeout_s,
            "task_path": str(task_path) if task_path else None,
            "dataset": str(dataset) if dataset else None,
            "task_ref": str(task_ref) if task_ref else None,
            "task_name": str(task_name) if task_name else None,
            "logical_agent": logical_agent,
            "effective_agent": effective_agent,
            "model": str(model),
            "environment_type": str(env_type),
            **phase_gate_metrics,
        },
    )
    try:
        proc = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=subprocess_timeout_s,
            env=build_harbor_child_env(),
        )
    except subprocess.TimeoutExpired as exc:
        write_trace_text(trace_dir, "harbor_stdout.log", exc.stdout)
        write_trace_text(trace_dir, "harbor_stderr.log", exc.stderr)
        metrics = {
            "runner": "harbor_cli",
            "command": redacted_cmd,
            "returncode": None,
            "stdout_tail": to_text(exc.stdout)[-4000:],
            "stderr_tail": to_text(exc.stderr)[-4000:],
            "output_dir": str(output_dir),
            "trace_dir": str(trace_dir),
            "timeout_policy": policy,
            "total_timeout_s": timeout_s,
            "subprocess_timeout_s": subprocess_timeout_s,
            "phase_timeout_mode": "absolute" if task_path else "multiplier",
            "absolute_phase_timeout_supported": bool(task_path),
            "logical_agent": logical_agent,
            "effective_agent": effective_agent,
            **phase_gate_metrics,
        }
        write_trace_json(trace_dir, "harbor_timeout.json", metrics)
        write_result("failed", None, "harbor_cli_timeout", metrics)
        return 0
    write_trace_text(trace_dir, "harbor_stdout.log", proc.stdout)
    write_trace_text(trace_dir, "harbor_stderr.log", proc.stderr)
    metrics: dict[str, Any] = {
        "runner": "harbor_cli",
        "command": redacted_cmd,
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-4000:],
        "output_dir": str(output_dir),
        "trace_dir": str(trace_dir),
        "timeout_policy": policy,
        "total_timeout_s": timeout_s,
        "subprocess_timeout_s": subprocess_timeout_s,
        "phase_timeout_mode": "absolute" if task_path else "multiplier",
        "absolute_phase_timeout_supported": bool(task_path),
        "logical_agent": logical_agent,
        "effective_agent": effective_agent,
        **phase_gate_metrics,
    }
    if not task_path:
        job_result = find_latest_json(output_dir, "result.json") or find_latest_json(output_dir, "results.json")
        if job_result is not None:
            status, reward, job_metrics = summarize_job_result(job_result)
            metrics.update(job_metrics)
            if proc.returncode != 0 and status == "completed":
                status = "failed"
            write_trace_json(trace_dir, "harbor_runner_metrics.json", metrics)
            write_result(status, reward, None if status == "completed" else "harbor_job_failed", metrics)
            return 0

    # BroRL sync: task_path mode maps one rollout to one Harbor trial.  Read the
    # current trial's result directly so concurrent replicas cannot steal each
    # other's reward from a shared output_dir.
    latest_result = find_trial_result(output_dir, trial_name) if task_path else find_latest_result(output_dir)
    if latest_result is not None:
        metrics["harbor_result_path"] = str(latest_result)
        data = json.loads(latest_result.read_text())
        verifier = data.get("verifier_result") if isinstance(data, dict) else None
        rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
        reward = first_reward(rewards)
        metrics["harbor_rewards"] = rewards
        if data.get("exception_info"):
            error_kind, exception_metrics = harbor_exception_contract(
                data,
                sensitive_values=(
                    contract.get("session_api_key"),
                    os.environ.get("OPENAI_API_KEY"),
                ),
            )
            metrics["harbor_exception"] = exception_metrics
            write_trace_json(trace_dir, "harbor_runner_metrics.json", metrics)
            write_result("failed", reward, error_kind, metrics)
            return 0
        write_trace_json(trace_dir, "harbor_runner_metrics.json", metrics)
        write_result("completed" if proc.returncode == 0 else "failed", reward, None if proc.returncode == 0 else "harbor_cli_failed", metrics)
        return 0

    if task_path:
        metrics["expected_harbor_result_path"] = str(output_dir / trial_name / "result.json")
        metrics["expected_harbor_results_path"] = str(output_dir / trial_name / "results.json")
    write_trace_json(trace_dir, "harbor_runner_metrics.json", metrics)
    write_result("failed", None, "harbor_result_missing", metrics)
    return 0


def agent_endpoint_args(agent: str, contract: dict[str, Any], params: dict[str, Any]) -> list[str]:
    base_url = os.environ["OPENAI_BASE_URL"]
    api_key = os.environ["OPENAI_API_KEY"]
    args = [
        "--ae",
        f"OPENAI_BASE_URL={base_url}",
        "--ae",
        f"OPENAI_API_KEY={api_key}",
    ]
    if agent == "terminus-2":
        # Terminus2 performs LLM calls on the host-side LiteLLM object, so
        # container env alone is insufficient. Pass host LLM kwargs explicitly.
        args.extend(["--agent-kwarg", f"api_base={base_url}"])
        args.extend(["--agent-kwarg", f"session_id={contract.get('session_api_key', '')}"])
        args.extend(["--agent-kwarg", f"llm_kwargs={json.dumps({'api_key': api_key})}"])
        model_info = params.get("model_info")
        if isinstance(model_info, dict):
            args.extend(["--agent-kwarg", f"model_info={json.dumps(model_info)}"])
        max_turns = params.get("max_turns")
        if max_turns is not None and int(max_turns) > 0:
            # Sync from BroRL TB2 plan: BroRL launch env owns rollout turn
            # limits; ROLL_harbor_server materializes them as Terminus2 kwargs.
            args.extend(["--agent-kwarg", f"max_turns={int(max_turns)}"])
            args.extend(["--agent-kwarg", "suppress_max_turns_warning=true"])
        threshold = params.get("proactive_summarization_threshold")
        if threshold is not None and int(threshold) > 0:
            # Sync from BroRL TB2 plan: keep a configurable free-token buffer
            # on the ROLL/LiteLLM side to absorb tokenizer accounting drift.
            args.extend(["--agent-kwarg", f"proactive_summarization_threshold={int(threshold)}"])
    return args


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        write_result("failed", None, type(exc).__name__, {"runner": "harbor_cli", "error": str(exc)})
        raise
