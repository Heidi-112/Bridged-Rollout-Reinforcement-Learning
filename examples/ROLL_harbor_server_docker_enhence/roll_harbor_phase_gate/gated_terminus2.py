"""Terminus2 adapter with a cross-process gate around agent setup."""

from __future__ import annotations

import inspect
import os
from typing import Any

import harbor
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.agents.terminus_2.tmux_session import TmuxSession
from harbor.environments.base import BaseEnvironment
from harbor.models.trial.paths import EnvironmentPaths

from .file_semaphore import PhaseGateConfigError, phase_gate


class HarborCompatibilityError(RuntimeError):
    """Raised when the installed Harbor API no longer matches this adapter."""


def _positive_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise PhaseGateConfigError(f"{name} must be a number, got {raw!r}") from exc
    if value <= 0:
        raise PhaseGateConfigError(f"{name} must be > 0")
    return value


def validate_harbor_compatibility(agent: Terminus2 | None = None) -> None:
    version = getattr(harbor, "__version__", None)
    if version != "0.20.0":
        raise HarborCompatibilityError(
            f"GatedTerminus2 requires reviewed Harbor 0.20.0, found {version!r}"
        )
    setup = getattr(Terminus2, "setup", None)
    if setup is None or list(inspect.signature(setup).parameters) != ["self", "environment"]:
        raise HarborCompatibilityError("Terminus2.setup signature has changed")
    for name in ("start", "_attempt_tmux_installation"):
        if not callable(getattr(TmuxSession, name, None)):
            raise HarborCompatibilityError(f"TmuxSession.{name} is missing")
    for name in ("_TOOL_INSTALL_TIMEOUT_SEC", "_TOOL_INSTALL_BUDGET_SEC"):
        if not hasattr(TmuxSession, name):
            raise HarborCompatibilityError(f"TmuxSession.{name} is missing")
    if agent is not None:
        for name in (
            "_record_terminal_session",
            "_tmux_pane_width",
            "_tmux_pane_height",
            "_extra_env",
        ):
            if not hasattr(agent, name):
                raise HarborCompatibilityError(f"Terminus2 instance field {name} is missing")


class ConfigurableTmuxSession(TmuxSession):
    """TmuxSession using rollout-safe installation timeout budgets."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        exec_timeout = _positive_float_env(
            "ROLL_HARBOR_TOOL_INSTALL_EXEC_TIMEOUT_S", 600.0
        )
        install_budget = _positive_float_env(
            "ROLL_HARBOR_TOOL_INSTALL_BUDGET_S", 900.0
        )
        if exec_timeout < 30:
            raise PhaseGateConfigError(
                "ROLL_HARBOR_TOOL_INSTALL_EXEC_TIMEOUT_S must be >= 30"
            )
        if install_budget < exec_timeout:
            raise PhaseGateConfigError(
                "ROLL_HARBOR_TOOL_INSTALL_BUDGET_S must be >= "
                "ROLL_HARBOR_TOOL_INSTALL_EXEC_TIMEOUT_S"
            )
        self._TOOL_INSTALL_TIMEOUT_SEC = exec_timeout
        self._TOOL_INSTALL_BUDGET_SEC = install_budget


class GatedTerminus2(Terminus2):
    """Terminus2 whose setup phase shares a host-wide concurrency gate."""

    async def setup(self, environment: BaseEnvironment) -> None:
        validate_harbor_compatibility(self)
        rollout_id = os.getenv("ROLL_ID")
        async with phase_gate("agent_setup", rollout_id):
            if self._record_terminal_session:
                local_recording_path = environment.trial_paths.agent_dir / "recording.cast"
                remote_recording_path = EnvironmentPaths.agent_dir / "recording.cast"
            else:
                local_recording_path = None
                remote_recording_path = None

            self._session = ConfigurableTmuxSession(
                session_name=self.name(),
                environment=environment,
                logging_path=EnvironmentPaths.agent_dir / "terminus_2.pane",
                local_asciinema_recording_path=local_recording_path,
                remote_asciinema_recording_path=remote_recording_path,
                pane_width=self._tmux_pane_width,
                pane_height=self._tmux_pane_height,
                extra_env=self._extra_env,
                user=environment.default_user,
            )
            await self._session.start()


__all__ = [
    "ConfigurableTmuxSession",
    "GatedTerminus2",
    "HarborCompatibilityError",
    "validate_harbor_compatibility",
]
