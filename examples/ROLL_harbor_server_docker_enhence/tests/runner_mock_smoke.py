"""Mocked real-runner smoke for run_harbor_task.py.

This does not require Harbor to be installed.  It executes the runner with a
mocked subprocess.run and verifies command construction plus result parsing.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile


def load_runner():
    path = Path(__file__).resolve().parents[1] / "run_harbor_task.py"
    spec = importlib.util.spec_from_file_location("run_harbor_task", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    runner = load_runner()
    with tempfile.TemporaryDirectory(prefix="harbor-runner-smoke-") as td:
        root = Path(td)
        contract_path = root / "contract.json"
        result_path = root / "result.json"
        output_dir = root / "harbor-output"
        contract_path.write_text(
            json.dumps(
                {
                    "rollout_id": "runner-harbor",
                    "task_id": "terminal-task",
                    "session_api_key": "runner-key",
                    "timeout_s": 60,
                    "timeout_policy": {
                        "schema_version": 1,
                        "total_timeout_s": 180,
                        "agent_timeout_s": 30,
                        "verifier_timeout_s": 120,
                    },
                    "rollout_params": {
                        "task_path": str(root / "task"),
                        "agent": "terminus-2",
                        "model": "openai/qwen3-8b",
                        "output_dir": str(output_dir),
                        "model_info": {"max_input_tokens": 131072, "max_output_tokens": 8192},
                    },
                }
            )
        )
        (root / "task").mkdir()

        seen: dict[str, object] = {}

        def fake_run(cmd, **kwargs):
            seen["cmd"] = cmd
            assert "harbor" == cmd[0]
            assert "trial" in cmd and "start" in cmd
            assert "--agent-kwarg" in cmd
            joined = "\n".join(cmd)
            assert "--agent-timeout\n30" in joined
            assert "--verifier-timeout\n120" in joined
            assert "api_base=http://127.0.0.1:18080/v1" in joined
            assert "session_id=runner-key" in joined
            assert "llm_kwargs=" in joined
            trial_dir = output_dir / "runner-harbor"
            trial_dir.mkdir(parents=True, exist_ok=True)
            (trial_dir / "result.json").write_text(
                json.dumps({"verifier_result": {"rewards": {"reward": 0.5}}})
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
                    "OPENAI_BASE_URL": "http://127.0.0.1:18080/v1",
                    "OPENAI_API_KEY": "runner-key",
                }
            )
            assert runner.main() == 0
        finally:
            runner.subprocess.run = old_run
            os.environ.clear()
            os.environ.update(old_env)

        result = json.loads(result_path.read_text())
        assert result["status"] == "completed", result
        assert result["reward"] == 0.5, result
        assert result["metrics"]["returncode"] == 0, result
        assert result["metrics"]["total_timeout_s"] == 180, result
        assert result["metrics"]["subprocess_timeout_s"] == 300, result
        print("ok")


if __name__ == "__main__":
    main()
