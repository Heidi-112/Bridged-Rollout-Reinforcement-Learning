"""ROLL Harbor server.

This CPU-side server implements the BroRL ROLL control protocol for
Harbor/terminal-bench-style rollouts. The protocol layer is self-contained.
Real Harbor execution is attached through ROLL_HARBOR_RUN_CMD in the CPU
environment. The command receives local-proxy model endpoints and writes a
small result JSON.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import signal
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from image_cache_maintenance import ImageCacheMaintenanceWorker
from image_cache_runner import docker_root_free_bytes
from project_cleanup import ProjectCleanupManager


TERMINAL = {"completed", "failed", "cancelled"}


def now() -> float:
    return time.time()


def compact_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def log(event: str, **fields: Any) -> None:
    print("[roll_harbor]", compact_json({"event": event, **fields}), flush=True)


@dataclass
class TaskState:
    req: dict[str, Any]
    rollout_id: str
    idem_key: str
    created_at: float
    deadline_mono: float
    status: str = "accepted"
    reward: float | None = None
    error_kind: str | None = None
    message: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    cleanup_ok: bool = True
    terminal_written: bool = False
    complete_queued: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    worker: threading.Thread | None = None
    watchdog: threading.Thread | None = None
    finalizer_started: bool = False
    cancellation_reason: str | None = None


class NodeCapacityLedger:
    def __init__(self, max_concurrent: int) -> None:
        self.max_concurrent = max(1, max_concurrent)
        self.active: set[str] = set()

    def reserve(self, rollout_id: str) -> bool:
        if len(self.active) >= self.max_concurrent:
            return False
        self.active.add(rollout_id)
        return True

    def release(self, rollout_id: str) -> None:
        self.active.discard(rollout_id)

    @property
    def capacity_used(self) -> int:
        return len(self.active)


class TaskRegistry:
    def __init__(self, max_concurrent: int) -> None:
        self.lock = threading.RLock()
        self.by_rollout: dict[str, TaskState] = {}
        self.by_idem: dict[str, str] = {}
        self.ledger = NodeCapacityLedger(max_concurrent)

    def create_pending(self, req: dict[str, Any], idem_key: str) -> tuple[TaskState, bool]:
        rollout_id = require_str(req, "rollout_id")
        timeout_s = rollout_total_timeout_s(req)
        if timeout_s <= 0:
            raise ValueError("rollout timeout must be positive")
        with self.lock:
            existing = self.by_idem.get(idem_key)
            if existing and existing in self.by_rollout:
                return self.by_rollout[existing], False
            if rollout_id in self.by_rollout:
                state = self.by_rollout[rollout_id]
                self.by_idem[idem_key] = rollout_id
                return state, False
            if not self.ledger.reserve(rollout_id):
                raise CapacityFull()
            state = TaskState(
                req=req,
                rollout_id=rollout_id,
                idem_key=idem_key,
                created_at=now(),
                deadline_mono=time.monotonic() + timeout_s,
                metrics={"timeout_policy": req.get("timeout_policy") or {}, "total_timeout_s": timeout_s},
            )
            self.by_rollout[rollout_id] = state
            self.by_idem[idem_key] = rollout_id
            return state, True

    def rollback_new(self, state: TaskState) -> None:
        with self.lock:
            if state.terminal_written:
                return
            self.by_rollout.pop(state.rollout_id, None)
            self.by_idem.pop(state.idem_key, None)
            self.ledger.release(state.rollout_id)
            state.done.set()

    def get(self, rollout_id: str) -> TaskState | None:
        with self.lock:
            return self.by_rollout.get(rollout_id)

    def mark_terminal(
        self,
        state: TaskState,
        *,
        status: str,
        reward: float | None,
        error_kind: str | None,
        message: str = "",
        cleanup_ok: bool = True,
        metrics: dict[str, Any] | None = None,
    ) -> bool:
        if status not in TERMINAL:
            raise ValueError(f"invalid terminal status: {status}")
        with self.lock:
            if state.terminal_written:
                return False
            state.status = status
            state.reward = reward
            state.error_kind = error_kind
            state.message = message
            state.cleanup_ok = cleanup_ok
            state.metrics.update(metrics or {})
            state.metrics.setdefault("completed_at", now())
            state.terminal_written = True
            state.done.set()
            self.ledger.release(state.rollout_id)
            return True


class CapacityFull(RuntimeError):
    pass


class RollServer:
    def __init__(self, *, host: str, port: int, max_concurrent: int) -> None:
        self.host = host
        self.port = port
        self.control_auth = os.getenv("ROLL_CONTROL_AUTH") or None
        self.registry = TaskRegistry(max_concurrent)
        self.local_proxy = os.getenv("ROLL_LOCAL_PROXY_URL", "http://127.0.0.1:8080").rstrip("/")
        self.agent_model_base = os.getenv("ROLL_AGENT_MODEL_BASE_URL", self.local_proxy).rstrip("/")
        self.public_base = os.getenv("ROLL_PUBLIC_BASE_URL", f"http://{host}:{port}").rstrip("/")
        default_runner = Path(__file__).with_name("run_harbor_task.py")
        self.run_cmd = os.getenv("ROLL_HARBOR_RUN_CMD", f"{sys.executable} {default_runner}").strip()
        self.enable_pure_smoke = os.getenv("ROLL_ENABLE_PURE_SMOKE", "0") == "1"
        self.default_reward = float(os.getenv("ROLL_DEFAULT_REWARD", "1.0"))
        self.cancel_grace_s = max(1.0, float(os.getenv("ROLL_HARBOR_CANCEL_GRACE_S", "30")))
        self.project_cleanup = ProjectCleanupManager.from_env()
        self.project_cleanup_reconciler = self.project_cleanup.start_reconciliation(log)
        self.image_cache_maintenance = ImageCacheMaintenanceWorker.from_env()
        self.image_cache_maintenance.start()

    def start(self, req: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
        try:
            self._validate_contract(req)
            idem_key = headers.get("Idempotency-Key") or headers.get("idempotency-key")
            idem_key = idem_key or str(req.get("idempotency_key") or f"{req['rollout_id']}:start")
            state, created = self.registry.create_pending(req, idem_key)
        except CapacityFull:
            return 429, {"error": "capacity_full", "retry_after": 5}
        except Exception as exc:
            return 400, {"error": "bad_rollout_start", "message": str(exc)}

        if not created:
            body = self._start_body(state)
            body["reused"] = True
            return 202, body

        try:
            self.project_cleanup.claim(state.rollout_id)
            self._configure_local_proxy(state)
        except Exception as exc:
            self.project_cleanup.release_claim(state.rollout_id)
            self.registry.rollback_new(state)
            return 502, {"error": "proxy_config_error", "message": str(exc)}

        state.worker = threading.Thread(target=self._run_and_report, args=(state,), daemon=True)
        state.worker.start()
        state.watchdog = threading.Thread(target=self._watchdog, args=(state,), daemon=True)
        state.watchdog.start()
        body = self._start_body(state)
        body["reused"] = False
        return 202, body

    def status(self, rollout_id: str) -> tuple[int, dict[str, Any]]:
        state = self.registry.get(rollout_id)
        if state is None:
            return 404, {"error": "unknown_rollout"}
        return 200, self._status_body(state)

    def cancel(self, rollout_id: str) -> tuple[int, dict[str, Any]]:
        state = self.registry.get(rollout_id)
        if state is None:
            return 404, {"error": "unknown_rollout"}
        with self.registry.lock:
            state.cancellation_reason = state.cancellation_reason or "request"
            state.metrics["cancellation_requested_at"] = now()
            state.metrics["cancellation_requested_by"] = state.cancellation_reason
            state.cancel_event.set()
        if state.worker is None or not state.worker.is_alive():
            self._start_orphan_finalizer(state)
        return 200, self._status_body(state)

    def metadata(self) -> dict[str, Any]:
        safe_agents = ["qwen-coder", "terminus-2"]
        if os.getenv("ROLL_ENABLE_CODEX", "0") == "1":
            safe_agents.append("codex")
        if os.getenv("ROLL_ENABLE_UNSAFE_HOST_ENV_AGENTS", "0") == "1":
            safe_agents.extend(["claude-code", "swe-agent"])
        try:
            docker_free = docker_root_free_bytes()
        except Exception:
            docker_free = None
        return {
            "kind": "harbor_terminal_bench",
            "supported_datasets": ["terminal-bench", "tb2"],
            "supported_agents": safe_agents,
            "disabled_agents_reason": {
                "claude-code": "host os.environ based; enable only after patch or one-rollout-per-process isolation",
                "swe-agent": "host os.environ based; enable only after patch or one-rollout-per-process isolation",
                "codex": "requires Responses API golden test unless ROLL_ENABLE_CODEX=1",
            },
            "supported_protocols": ["openai"],
            "sandbox_backend": os.getenv("ROLL_SANDBOX_BACKEND", "harbor"),
            "max_concurrent": self.registry.ledger.max_concurrent,
            "capacity_used": self.registry.ledger.capacity_used,
            "accepting": self.registry.ledger.capacity_used < self.registry.ledger.max_concurrent,
            "control_auth_required": self.control_auth is not None,
            "local_proxy": self.local_proxy,
            "agent_model_base": self.agent_model_base,
            "docker_root_free_bytes": docker_free,
            "project_cleanup": self.project_cleanup.snapshot(),
            "image_cache_maintenance": self.image_cache_maintenance.snapshot(),
        }

    def _validate_contract(self, req: dict[str, Any]) -> None:
        require_str(req, "rollout_id")
        require_str(req, "task_id")
        require_str(req, "session_api_key")
        mode = agent_access_mode(req)
        if mode == "relay_proxy":
            require_str(req, "relay_session_id")
            if req.get("roll_proxy_required") is not True:
                raise ValueError("roll_proxy_required must be true for relay_proxy")
        elif mode == "direct_proxy":
            require_str(req, "proxy_root_url")
            if req.get("roll_proxy_required") is not True:
                raise ValueError("roll_proxy_required must be true for direct_proxy")
        else:
            if req.get("roll_proxy_required") is True:
                raise ValueError("roll_proxy_required must be false for direct_bypass")
            require_str(req, "proxy_root_url")
            require_base_url(req, "openai")
        agent = str(req.get("rollout_params", {}).get("agent") or "qwen-coder")
        if agent in {"claude-code", "swe-agent"} and os.getenv("ROLL_ENABLE_UNSAFE_HOST_ENV_AGENTS", "0") != "1":
            raise ValueError(f"{agent} is disabled until per-trial env isolation is patched or process-isolated")
        if agent == "codex" and os.getenv("ROLL_ENABLE_CODEX", "0") != "1":
            raise ValueError("codex is disabled until Responses API golden tests pass; set ROLL_ENABLE_CODEX=1 to opt in")

    def _configure_local_proxy(self, state: TaskState) -> None:
        mode = agent_access_mode(state.req)
        if mode == "direct_bypass":
            return
        body = {"session_api_key": state.req["session_api_key"]}
        if mode == "relay_proxy":
            body.update({"backend_mode": "relay", "relay_session_id": state.req["relay_session_id"]})
        else:
            body.update({"backend_mode": "direct", "bro_base_url": state.req["proxy_root_url"]})
        post_json(f"{self.local_proxy}/session/configure", body, timeout=10)
        log("proxy_configured", rollout_id=state.rollout_id, agent_access_mode=mode, relay_session_id=state.req.get("relay_session_id"))

    def _watchdog(self, state: TaskState) -> None:
        remaining = max(0.0, state.deadline_mono - time.monotonic())
        state.done.wait(timeout=remaining)
        if state.done.is_set():
            return
        with self.registry.lock:
            if state.done.is_set():
                return
            state.cancellation_reason = "deadline"
            state.metrics["deadline_mono"] = state.deadline_mono
            state.metrics["cancellation_requested_at"] = now()
            state.metrics["cancellation_requested_by"] = "deadline"
            state.cancel_event.set()
        log("deadline_cancellation_requested", rollout_id=state.rollout_id)
        if state.worker is None or not state.worker.is_alive():
            self._start_orphan_finalizer(state)

    def _run_and_report(self, state: TaskState) -> None:
        status: str = "failed"
        reward: float | None = None
        error_kind: str | None = "run_error"
        message = ""
        metrics: dict[str, Any] = {"runner": "harbor_terminal_bench"}
        try:
            state.status = "running"
            if state.cancel_event.is_set():
                raise Cancelled()
            if self.run_cmd and not self.enable_pure_smoke:
                status, reward, error_kind, metrics = self._run_external(state)
            elif self.enable_pure_smoke:
                status, reward, error_kind, metrics = self._run_pure_rollout(state)
            else:
                raise RuntimeError("ROLL_HARBOR_RUN_CMD is empty and ROLL_ENABLE_PURE_SMOKE is not enabled")
        except Cancelled:
            status, reward = "cancelled", 0.0
            error_kind = "deadline" if state.cancellation_reason == "deadline" else "cancelled"
        except Exception as exc:
            if state.cancel_event.is_set():
                status, reward = "cancelled", 0.0
                error_kind = "deadline" if state.cancellation_reason == "deadline" else "cancelled"
            else:
                status, reward, error_kind, message = "failed", None, type(exc).__name__, str(exc)
        finally:
            cleanup_result = self._cleanup_total(state, reason=f"terminal:{status}:{error_kind or 'none'}")
            cleanup_ok = bool(cleanup_result.get("ok"))
            metrics["project_cleanup"] = cleanup_result
            terminal_written = self.registry.mark_terminal(
                state,
                status=status,
                reward=reward,
                error_kind=error_kind,
                message=message,
                cleanup_ok=cleanup_ok,
                metrics=metrics,
            )
            if terminal_written:
                self._complete_via_local_proxy(state)
            self.image_cache_maintenance.request(state.rollout_id)

    def _run_external(self, state: TaskState) -> tuple[str, float | None, str | None, dict[str, Any]]:
        with tempfile.TemporaryDirectory(prefix=f"roll-harbor-{state.rollout_id}-") as td:
            contract_path = Path(td) / "contract.json"
            result_path = Path(td) / "result.json"
            contract_path.write_text(json.dumps(state.req, ensure_ascii=False, indent=2))
            env = dict(os.environ)
            env.update(self._runner_env(state, str(contract_path), str(result_path)))
            proc = subprocess.Popen(shlex.split(self.run_cmd), env=env, start_new_session=True)
            while proc.poll() is None:
                deadline_reached = time.monotonic() >= state.deadline_mono
                if state.cancel_event.is_set() or deadline_reached:
                    if deadline_reached and state.cancellation_reason is None:
                        state.cancellation_reason = "deadline"
                    state.metrics["runner_termination"] = terminate_process_group(
                        proc,
                        grace_s=self.cancel_grace_s,
                    )
                    raise Cancelled()
                time.sleep(0.2)
            if proc.returncode != 0:
                return "failed", None, "external_command_failed", {"returncode": proc.returncode}
            if result_path.exists():
                result = json.loads(result_path.read_text())
                return normalize_result(result, self.default_reward)
            return "completed", self.default_reward, None, {"external_result": "default"}

    def _run_pure_rollout(self, state: TaskState) -> tuple[str, float | None, str | None, dict[str, Any]]:
        body = {
            "model": state.req.get("rollout_params", {}).get("model", "qwen3"),
            "messages": [
                {"role": "system", "content": "You are running a Harbor terminal-bench pure rollout smoke."},
                {"role": "user", "content": f"Terminal task {state.req.get('task_id')}"},
            ],
            "stream": False,
        }
        post_json(
            f"{self._openai_base_url(state)}/chat/completions",
            body,
            headers={
                "Authorization": f"Bearer {state.req['session_api_key']}",
                "Idempotency-Key": f"{state.rollout_id}:llm:0",
                "X-Bro-Rollout-Id": state.rollout_id,
            },
            timeout=min(600, max(1, int(state.deadline_mono - time.monotonic()))),
        )
        return "completed", self.default_reward, None, {"pure_rollout": True}

    def _runner_env(self, state: TaskState, contract_path: str, result_path: str) -> dict[str, str]:
        model_base = self._agent_model_base_url(state)
        return {
            "ROLL_CONTRACT_PATH": contract_path,
            "ROLL_RESULT_PATH": result_path,
            "ROLL_ID": state.rollout_id,
            "ROLL_LOCAL_PROXY_BASE_URL": model_base,
            "OPENAI_BASE_URL": f"{model_base}/v1",
            "OPENAI_API_KEY": state.req["session_api_key"],
            "ANTHROPIC_BASE_URL": model_base,
            "ANTHROPIC_API_KEY": state.req["session_api_key"],
            "SESSION_ID": state.req["session_api_key"],
            "TASK_ID": str(state.req.get("task_id", "")),
        }

    def _complete_via_local_proxy(self, state: TaskState) -> None:
        body = {
            "rollout_id": state.rollout_id,
            "status": state.status,
            "reward": state.reward,
            "error_kind": state.error_kind,
            "cleanup_ok": state.cleanup_ok,
            "metrics": state.metrics,
        }
        headers = {
            "Authorization": f"Bearer {state.req['session_api_key']}",
            "Idempotency-Key": f"{state.rollout_id}:complete",
        }
        target = f"{self.local_proxy}/rl/complete"
        if agent_access_mode(state.req) == "direct_bypass":
            target = f"{state.req['proxy_root_url'].rstrip('/')}/rl/complete"
        for attempt in range(1, 4):
            try:
                post_json(target, body, headers=headers, timeout=10)
                state.complete_queued = True
                log("complete_queued", rollout_id=state.rollout_id, status=state.status)
                if agent_access_mode(state.req) != "direct_bypass":
                    try:
                        post_json(
                            f"{self.local_proxy}/session/close",
                            {"session_api_key": state.req["session_api_key"]},
                            timeout=5,
                        )
                        log("proxy_session_closed", rollout_id=state.rollout_id)
                    except Exception as exc:
                        log("proxy_session_close_error", rollout_id=state.rollout_id, error=str(exc)[:300])
                return
            except Exception as exc:
                log("complete_error", rollout_id=state.rollout_id, attempt=attempt, error=str(exc)[:300])
                time.sleep(0.5 * attempt)

    def _cleanup_total(self, state: TaskState, *, reason: str) -> dict[str, Any]:
        result = self.project_cleanup.cleanup(state.rollout_id, reason=reason)
        log("project_cleanup", **self.project_cleanup.log_fields(result))
        return result

    def _start_orphan_finalizer(self, state: TaskState) -> None:
        with self.registry.lock:
            if state.terminal_written or state.finalizer_started:
                return
            state.finalizer_started = True
        threading.Thread(
            target=self._finalize_orphan,
            args=(state,),
            name=f"roll-harbor-finalize-{state.rollout_id}",
            daemon=True,
        ).start()

    def _finalize_orphan(self, state: TaskState) -> None:
        reason = state.cancellation_reason or "worker_missing"
        cleanup_result = self._cleanup_total(state, reason=f"orphan:{reason}")
        metrics = {
            "orphan_finalizer": True,
            "cancelled_by": reason,
            "project_cleanup": cleanup_result,
        }
        if self.registry.mark_terminal(
            state,
            status="cancelled",
            reward=0.0,
            error_kind="deadline" if reason == "deadline" else "cancelled",
            cleanup_ok=bool(cleanup_result.get("ok")),
            metrics=metrics,
        ):
            self._complete_via_local_proxy(state)
        self.image_cache_maintenance.request(state.rollout_id)

    def _agent_model_base_url(self, state: TaskState) -> str:
        if agent_access_mode(state.req) == "direct_bypass":
            return state.req["proxy_root_url"].rstrip("/")
        return self.agent_model_base

    def _openai_base_url(self, state: TaskState) -> str:
        if agent_access_mode(state.req) == "direct_bypass":
            return require_base_url(state.req, "openai").rstrip("/")
        return f"{self.agent_model_base}/v1"

    def _start_body(self, state: TaskState) -> dict[str, Any]:
        return {
            "rollout_id": state.rollout_id,
            "status": state.status,
            "status_url": f"{self.public_base}/rollout/{state.rollout_id}/status",
            "cancel_url": f"{self.public_base}/rollout/{state.rollout_id}/cancel",
        }

    def _status_body(self, state: TaskState) -> dict[str, Any]:
        return {
            "rollout_id": state.rollout_id,
            "status": state.status,
            "reward": state.reward,
            "error_kind": state.error_kind,
            "message": state.message,
            "cleanup_ok": state.cleanup_ok,
            "complete_queued": state.complete_queued,
            "metrics": state.metrics,
        }


class Cancelled(RuntimeError):
    pass


def normalize_result(result: dict[str, Any], default_reward: float) -> tuple[str, float | None, str | None, dict[str, Any]]:
    status = str(result.get("status") or "completed")
    if status not in TERMINAL:
        status = "failed"
    reward = result.get("reward", default_reward if status == "completed" else None)
    reward_f = None if reward is None else float(reward)
    error_kind = result.get("error_kind")
    metrics = result.get("metrics") if isinstance(result.get("metrics"), dict) else {}
    return status, reward_f, None if error_kind is None else str(error_kind), metrics


def agent_access_mode(req: dict[str, Any]) -> str:
    # Sync from BroRL direct/relay dual-branch design: missing mode means the
    # historical relay contract, so existing relay deployments stay default.
    mode = str(req.get("agent_access_mode") or "").strip().lower()
    if not mode:
        return "relay_proxy" if req.get("roll_proxy_required") is True else "direct_bypass"
    if mode not in {"relay_proxy", "direct_proxy", "direct_bypass"}:
        raise ValueError("agent_access_mode must be relay_proxy, direct_proxy, or direct_bypass")
    return mode


def rollout_total_timeout_s(req: dict[str, Any]) -> float:
    policy = req.get("timeout_policy") if isinstance(req.get("timeout_policy"), dict) else {}
    value = policy.get("total_timeout_s") if isinstance(policy, dict) else None
    if value is None:
        value = req.get("timeout_s")
    return float(value or 1800.0)


def terminate_process(proc: subprocess.Popen[Any]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        proc.terminate()


def kill_process(proc: subprocess.Popen[Any]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        proc.kill()


def terminate_process_group(proc: subprocess.Popen[Any], *, grace_s: float) -> dict[str, Any]:
    started = time.monotonic()
    terminate_process(proc)
    forced = False
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        forced = True
        kill_process(proc)
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
    return {
        "grace_s": grace_s,
        "forced_sigkill": forced,
        "returncode": proc.poll(),
        "elapsed_s": round(time.monotonic() - started, 3),
    }


def require_base_url(req: dict[str, Any], name: str) -> str:
    urls = req.get("inference_base_urls")
    if not isinstance(urls, dict):
        raise ValueError("inference_base_urls is required")
    value = urls.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"inference_base_urls.{name} is required")
    return value


def require_str(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} is required")
    return value


def post_json(url: str, body: dict[str, Any], *, headers: dict[str, str] | None = None, timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"POST {url} failed {exc.code}: {raw}") from exc


def read_json(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length", "0") or "0")
    raw = handler.rfile.read(length) if length else b"{}"
    return json.loads(raw.decode("utf-8")) if raw else {}


def send_json(handler: BaseHTTPRequestHandler, status: int, body: dict[str, Any]) -> None:
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


def make_handler(server: RollServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "ROLLHarbor/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def authorized(self) -> bool:
            if server.control_auth is None:
                return True
            authorization = self.headers.get("Authorization", "")
            expected = f"Bearer {server.control_auth}"
            if hmac.compare_digest(authorization, expected):
                return True
            send_json(self, 401, {"error": "unauthorized"})
            return False

        def do_GET(self) -> None:
            if self.path == "/healthz":
                send_json(
                    self,
                    200,
                    {
                        "ok": True,
                        "kind": "harbor_terminal_bench",
                        "accepting": server.registry.ledger.capacity_used < server.registry.ledger.max_concurrent,
                        "capacity_used": server.registry.ledger.capacity_used,
                        "control_auth_required": server.control_auth is not None,
                    },
                )
                return
            if self.path == "/metadata":
                if not self.authorized():
                    return
                send_json(self, 200, server.metadata())
                return
            if self.path.startswith("/rollout/") and self.path.endswith("/status"):
                if not self.authorized():
                    return
                rollout_id = self.path.split("/")[2]
                status, body = server.status(rollout_id)
                send_json(self, status, body)
                return
            send_json(self, 404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path == "/rollout/start":
                if not self.authorized():
                    return
                status, body = server.start(read_json(self), dict(self.headers))
                send_json(self, status, body)
                return
            if self.path.startswith("/rollout/") and self.path.endswith("/cancel"):
                if not self.authorized():
                    return
                rollout_id = self.path.split("/")[2]
                status, body = server.cancel(rollout_id)
                send_json(self, status, body)
                return
            send_json(self, 404, {"error": "not_found"})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.getenv("ROLL_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("ROLL_PORT", "18081")))
    parser.add_argument("--max-concurrent", type=int, default=int(os.getenv("ROLL_MAX_CONCURRENT", "8")))
    args = parser.parse_args()
    server = RollServer(host=args.host, port=args.port, max_concurrent=args.max_concurrent)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(server))
    log("listen", host=args.host, port=args.port, max_concurrent=args.max_concurrent, local_proxy=server.local_proxy)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        server.image_cache_maintenance.stop(timeout_s=5.0)


if __name__ == "__main__":
    main()
