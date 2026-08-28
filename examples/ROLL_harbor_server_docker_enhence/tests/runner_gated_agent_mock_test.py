"""Runner command, timeout, import-path, and redaction checks."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_runner():
    path = Path(__file__).resolve().parents[1] / "run_harbor_task.py"
    spec = importlib.util.spec_from_file_location("run_harbor_task_gated", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    runner = load_runner()
    with tempfile.TemporaryDirectory(prefix="runner-gated-") as td:
        root = Path(td)
        contract_path = root / "contract.json"
        result_path = root / "result.json"
        output_dir = root / "output"
        task_dir = root / "task"
        task_dir.mkdir()
        contract_path.write_text(
            json.dumps(
                {
                    "rollout_id": "gated-runner",
                    "task_id": "task",
                    "session_api_key": "runner-secret",
                    "timeout_policy": {
                        "schema_version": 1,
                        "total_timeout_s": 7200,
                        "agent_timeout_s": 600,
                        "verifier_timeout_s": 120,
                        "agent_setup_timeout_s": None,
                    },
                    "rollout_params": {
                        "task_path": str(task_dir),
                        "agent": "terminus-2",
                        "model": "openai/qwen",
                        "output_dir": str(output_dir),
                    },
                }
            )
        )
        seen: dict[str, object] = {}

        def fake_run(cmd, **kwargs):
            seen["cmd"] = cmd
            seen["env"] = kwargs.get("env")
            assert runner.GATED_TERMINUS2_SPEC in cmd
            assert cmd.count("--agent-setup-timeout") == 1
            setup_index = cmd.index("--agent-setup-timeout")
            assert float(cmd[setup_index + 1]) == 151
            joined = "\n".join(cmd)
            assert "session_id=runner-secret" in joined
            assert "OPENAI_API_KEY=runner-secret" in joined
            trial_dir = output_dir / "gated-runner"
            trial_dir.mkdir(parents=True, exist_ok=True)
            (trial_dir / "result.json").write_text(
                json.dumps({"verifier_result": {"rewards": {"reward": 1.0}}})
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        old_run = runner.subprocess.run
        old_env = os.environ.copy()
        try:
            runner.subprocess.run = fake_run
            os.environ.update(
                {
                    "ROLL_CONTRACT_PATH": str(contract_path),
                    "ROLL_RESULT_PATH": str(result_path),
                    "ROLL_ID": "gated-runner",
                    "OPENAI_BASE_URL": "http://127.0.0.1:18080/v1",
                    "OPENAI_API_KEY": "runner-secret",
                    "ROLL_HARBOR_AGENT_SETUP_MAX_CONCURRENT": "1",
                    "ROLL_HARBOR_AGENT_SETUP_GATE_WAIT_TIMEOUT_S": "1",
                    "ROLL_HARBOR_AGENT_SETUP_TIMEOUT_S": "151",
                    "ROLL_HARBOR_TOOL_INSTALL_EXEC_TIMEOUT_S": "30",
                    "ROLL_HARBOR_TOOL_INSTALL_BUDGET_S": "30",
                    "ROLL_HARBOR_PHASE_GATE_ROOT": str(root / "locks"),
                    "ROLL_HARBOR_PHASE_GATE_EVENT_LOG": str(root / "events.jsonl"),
                }
            )
            assert runner.main() == 0
        finally:
            runner.subprocess.run = old_run
            os.environ.clear()
            os.environ.update(old_env)

        child_env = seen["env"]
        assert isinstance(child_env, dict)
        assert child_env["PYTHONPATH"].split(os.pathsep)[0] == str(runner.PROJECT_ROOT)
        trace = json.loads((output_dir / "gated-runner" / "harbor_command.json").read_text())
        serialized = json.dumps(trace)
        assert "runner-secret" not in serialized
        assert trace["logical_agent"] == "terminus-2"
        assert trace["effective_agent"] == runner.GATED_TERMINUS2_SPEC
        assert trace["agent_setup_gate_limit"] == 1
        result = json.loads(result_path.read_text())
        assert result["status"] == "completed", result
        assert "runner-secret" not in json.dumps(result)

        try:
            runner.validate_harbor_args(["--agent", "nop"])
        except RuntimeError:
            pass
        else:
            raise AssertionError("managed --agent override was accepted")
    print("ok")


if __name__ == "__main__":
    main()
