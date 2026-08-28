from __future__ import annotations

import asyncio
import logging
import os
import secrets
import time
import traceback
import uuid
from typing import Any

from slime.utils.types import Sample

from .generate import _State
from .generate import _run_finally
from .generate import _sampling_defaults
from .generate import _slime_rollout_aborted
from .generate import _task_id
from .generate import _wait_or_status_fallback
from .roll.client import RolloutAbortedByTrainer
from .roll.client import RolloutHandle
from .roll.client import build_contract
from .roll.concurrency import safe_release
from .sample_builder import abort_sample
from .sample_builder import build_samples

logger = logging.getLogger(__name__)

_AGENT_TIMEOUT_POLICY_ENV = "BRO_TB_AGENT_TIMEOUT_POLICY"
_AGENT_TIMEOUT_ERROR_KIND = "AgentTimeoutError"
_AGENT_TIMEOUT_POLICY_ABORT = "abort"
_AGENT_TIMEOUT_POLICY_ZERO_REWARD = "zero_reward"


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _int_value(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _float_value(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _positive(value: float | None) -> float | None:
    if value is None or value <= 0:
        return None
    return value


def _agent_timeout_policy() -> str:
    raw = os.getenv(_AGENT_TIMEOUT_POLICY_ENV, _AGENT_TIMEOUT_POLICY_ABORT)
    policy = raw.strip().lower().replace("-", "_")
    if policy not in {_AGENT_TIMEOUT_POLICY_ABORT, _AGENT_TIMEOUT_POLICY_ZERO_REWARD}:
        raise ValueError(f"{_AGENT_TIMEOUT_POLICY_ENV} must be abort or zero_reward, got {raw!r}")
    return policy


def _terminal_result_action(result: Any, *, agent_timeout_policy: str) -> str:
    if result.status == "completed":
        return "completed"
    if (
        result.status == "failed"
        and result.error_kind == _AGENT_TIMEOUT_ERROR_KIND
        and agent_timeout_policy == _AGENT_TIMEOUT_POLICY_ZERO_REWARD
    ):
        return "agent_timeout_zero_reward"
    return "abort"


def _annotate_terminal_outcome(
    sample: Sample,
    *,
    status: str,
    error_kind: str | None,
    training_outcome: str,
    reward_override: float | None = None,
) -> None:
    metadata = {
        **(sample.metadata or {}),
        "brorl_terminal_status": status,
        "brorl_error_kind": error_kind,
        "brorl_training_outcome": training_outcome,
    }
    if reward_override is not None:
        metadata["brorl_reward_override"] = float(reward_override)
    sample.metadata = metadata


def _build_agent_timeout_samples(
    *,
    sample: Sample,
    turns: list[Any],
    tokenizer: Any,
    export_style: str,
    discount_factor: float,
) -> list[Sample]:
    _annotate_terminal_outcome(
        sample,
        status="failed",
        error_kind=_AGENT_TIMEOUT_ERROR_KIND,
        training_outcome="pending_agent_timeout_export",
        reward_override=0.0,
    )
    outputs = build_samples(
        sample=sample,
        turns=turns,
        reward=0.0,
        tokenizer=tokenizer,
        export_style=export_style,
        discount_factor=discount_factor,
    )
    trainable = bool(outputs) and all(not output.remove_sample for output in outputs)
    training_outcome = "agent_timeout_zero_reward" if trainable else "agent_timeout_no_turns_abort"
    for output in outputs:
        _annotate_terminal_outcome(
            output,
            status="failed",
            error_kind=_AGENT_TIMEOUT_ERROR_KIND,
            training_outcome=training_outcome,
            reward_override=0.0,
        )
        if not trainable:
            output.metadata["brorl_abort_reason"] = "agent_timeout_no_token_cache"
    return outputs


def _roll_model_info(md: dict[str, Any], *, model_name: str | None = None) -> dict[str, Any]:
    old = md.get("model_info") if isinstance(md.get("model_info"), dict) else {}
    # Sync from TB2 qwen3-30B-A3B plan: ROLL-side LiteLLM context accounting
    # is controlled by BroRL launch env, not by stale jsonl metadata.
    max_input = _int_env("TB2_MODEL_MAX_INPUT_TOKENS", _int_value(old.get("max_input_tokens"), 131072))
    max_output = _int_env("TB2_MODEL_MAX_OUTPUT_TOKENS", _int_value(old.get("max_output_tokens"), 8192))
    model_info = {
        **old,
        "max_input_tokens": max_input,
        "max_output_tokens": max_output,
        "input_cost_per_token": float(old.get("input_cost_per_token", 0.0)),
        "output_cost_per_token": float(old.get("output_cost_per_token", 0.0)),
    }
    if model_name:
        model_info["name"] = model_name
    return model_info


def _terminal_bench_rollout_params(args: Any, sample: Sample, sampling_params: dict[str, Any]) -> dict[str, Any]:
    """Build the ROLL_harbor_server contract payload for terminal-bench tasks.

    Sync from the TB2/qwen3-30B-A3B rollout plan: ROLL_harbor_server reads
    task_path/model/environment_type/model_info from rollout_params top level,
    while the generic BroRL generate entry only preserves those fields inside
    rollout_params.task.  This wrapper keeps the old generic entry untouched and
    makes Harbor terminal-bench task dispatch explicit.
    """

    md = dict(sample.metadata or {})
    max_turns = int(os.getenv("BRO_ROLLOUT_MAX_TURNS", getattr(args, "rollout_max_turns", 0) or 0))
    params: dict[str, Any] = {
        "task": md,
        "prompt": sample.prompt,
        "sampling_params": dict(sampling_params or {}),
        "max_turns": max_turns,
        "dataset": os.getenv("TB2_DATASET", str(md.get("dataset") or "terminal-bench-2.0")),
        "agent": os.getenv("TB2_HARBOR_AGENT", str(md.get("agent") or "terminus-2")),
        "model": os.getenv("TB2_HARBOR_MODEL", str(md.get("model") or "openai/qwen3-30b-a3b")),
        "environment_type": os.getenv("TB2_HARBOR_ENVIRONMENT_TYPE", str(md.get("environment_type") or "docker")),
    }

    for key in (
        "task_path",
        "task_ref",
        "task_name",
        "output_dir",
        "harbor_args",
        "tools",
        "mcp",
        "runtime",
        "harness",
        "task_format",
    ):
        if key in md:
            params[key] = md[key]

    output_dir = os.getenv("TB2_HARBOR_OUTPUT_DIR")
    if output_dir and "output_dir" not in params:
        params["output_dir"] = output_dir

    params["model_info"] = _roll_model_info(md, model_name=params["model"])

    threshold = os.getenv("TB2_PROACTIVE_SUMMARIZATION_THRESHOLD")
    if threshold not in (None, ""):
        params["proactive_summarization_threshold"] = _int_env("TB2_PROACTIVE_SUMMARIZATION_THRESHOLD", 8000)

    return params


def _terminal_bench_timeout_policy(cfg: Any, md: dict[str, Any]) -> dict[str, Any]:
    is_tb21 = str(md.get("benchmark_version") or "") == "2.1" or str(md.get("dataset") or "") == "terminal-bench-2.1"
    dynamic = _bool_env("BRO_TB_DYNAMIC_TIMEOUTS", is_tb21)
    timeouts = md.get("timeouts") if isinstance(md.get("timeouts"), dict) else {}
    sandbox = md.get("sandbox") if isinstance(md.get("sandbox"), dict) else {}

    raw_agent = _positive(_float_value(timeouts.get("agent_timeout_sec"), 0.0))
    verifier = _positive(_float_value(timeouts.get("verifier_timeout_sec"), 0.0))
    build = _positive(_float_value(sandbox.get("build_timeout_sec"), 0.0))

    default_agent = _float_env("BRO_TB_DEFAULT_AGENT_TIMEOUT_S", min(float(cfg.rollout_timeout_s), 3600.0))
    default_verifier = _float_env("BRO_TB_DEFAULT_VERIFIER_TIMEOUT_S", 600.0)
    default_build = _float_env("BRO_TB_DEFAULT_BUILD_TIMEOUT_S", 600.0)
    agent_cap = _float_env("BRO_TB_AGENT_TIMEOUT_CAP_S", default_agent)
    overhead = _float_env("BRO_TB_TIMEOUT_OVERHEAD_S", 600.0)
    total_max = _float_env("BRO_TB_TIMEOUT_TOTAL_MAX_S", 0.0)

    agent_raw = raw_agent or default_agent
    if agent_cap > 0:
        agent = min(agent_raw, agent_cap)
    else:
        agent = agent_raw
    verifier_budget = verifier or default_verifier
    build_budget = build or default_build

    if not dynamic:
        return {
            "schema_version": 1,
            "total_timeout_s": max(1.0, float(cfg.rollout_timeout_s)),
            "source": "global_default",
            "dynamic": False,
            "reason": "BRO_TB_DYNAMIC_TIMEOUTS=0",
        }

    total = max(float(cfg.rollout_timeout_s), agent + verifier_budget + build_budget + max(0.0, overhead))
    truncated = False
    if total_max > 0 and total > total_max:
        total = total_max
        truncated = True
    source = "task_metadata" if (raw_agent or verifier or build) else "global_default"

    return {
        "schema_version": 1,
        "total_timeout_s": max(1.0, float(total)),
        "agent_timeout_s": max(1.0, float(agent)),
        "verifier_timeout_s": max(1.0, float(verifier_budget)),
        "environment_build_timeout_s": max(1.0, float(build_budget)),
        "agent_setup_timeout_s": None,
        "rollout_overhead_s": max(0.0, float(overhead)),
        "source": source,
        "dynamic": dynamic,
        "truncated": truncated,
        "reason": (
            f"verifier={verifier_budget}, agent_raw={agent_raw}, "
            f"agent={agent}, build={build_budget}, overhead={overhead}"
        ),
    }


async def generate(
    args: Any,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> list[Sample]:
    del evaluation
    agent_timeout_policy = _agent_timeout_policy()
    state = _State(args)
    cfg = state.cfg
    sid = secrets.token_urlsafe(32).rstrip("=")
    rollout_id = f"tb2-{_task_id(sample)}-{uuid.uuid4().hex[:10]}"
    sample.session_id = sid

    permit = None
    handle: RolloutHandle | None = None
    started = False
    got_terminal = False
    t0 = time.monotonic()

    def _abort_check() -> bool:
        return _slime_rollout_aborted(args)

    try:
        permit = await state.concurrency.acquire(rollout_id)
        # Dynamic sampling: slime may have filled the batch while this surplus
        # rollout queued at the concurrency gate — exit before dispatch.
        if _abort_check():
            raise RolloutAbortedByTrainer(rollout_id)
        md = dict(sample.metadata or {})
        timeout_policy = _terminal_bench_timeout_policy(cfg, md)
        total_timeout_s = float(timeout_policy["total_timeout_s"])
        deadline = time.monotonic() + total_timeout_s
        session_ttl_s = max(
            float(cfg.active_session_ttl_s),
            total_timeout_s + float(cfg.callback_relay_complete_ttl_s) + float(cfg.session_ttl_margin_s),
        )
        callback_ttl_s = max(
            float(cfg.callback_relay_ttl_s),
            total_timeout_s + float(cfg.callback_relay_complete_ttl_s) + float(cfg.callback_relay_ttl_margin_s),
        )
        await state.proxy.register_route(
            sid,
            rollout_id,
            sampling_defaults=_sampling_defaults(args, sampling_params),
            max_context_tokens=cfg.max_context_tokens,
            ttl_s=session_ttl_s,
        )
        endpoint = state.pool.choose({"task_id": _task_id(sample)})
        handle = state.client.make_handle(endpoint, rollout_id)
        urls = await state.client.prepare_callback_route(sid, rollout_id, sid, ttl_s=callback_ttl_s)
        timeout_s = deadline - time.monotonic() - cfg.relay_margin_s
        if timeout_s <= cfg.min_remote_timeout_s:
            raise asyncio.TimeoutError("rollout budget exhausted before dispatch")

        rollout_params = _terminal_bench_rollout_params(args, sample, sampling_params)
        rollout_params["timeout_policy"] = timeout_policy
        contract = build_contract(
            sid=sid,
            rollout_id=rollout_id,
            task_id=_task_id(sample),
            timeout_s=timeout_s,
            urls=urls,
            rollout_params=rollout_params,
            agent_access_mode=cfg.roll_agent_access_mode,
            timeout_policy=timeout_policy,
        )
        started = True
        await state.client.start_rollout(
            handle,
            contract,
            wait_deadline_mono=deadline - cfg.relay_margin_s - cfg.min_remote_timeout_s,
            abort_check=_abort_check,
        )
        result = await _wait_or_status_fallback(
            state,
            sid,
            rollout_id,
            handle,
            timeout_s=max(1.0, deadline - time.monotonic()),
            abort_check=_abort_check,
        )
        got_terminal = result.terminal
        action = _terminal_result_action(result, agent_timeout_policy=agent_timeout_policy)
        if action == "abort":
            _annotate_terminal_outcome(
                sample,
                status=result.status,
                error_kind=result.error_kind,
                training_outcome="infra_abort",
            )
            return abort_sample(sample, f"rollout_{result.status}:{result.error_kind or 'unknown'}", tokenizer=state.tokenizer)

        if action == "agent_timeout_zero_reward":
            turns = await state.proxy.finish_route(sid)
            outputs = _build_agent_timeout_samples(
                sample=sample,
                turns=turns,
                tokenizer=state.tokenizer,
                export_style=cfg.export_style,
                discount_factor=cfg.discount_factor,
            )
            logger.info(
                "[BroRL-TB2] AgentTimeout outcome=%s rollout_id=%s turns=%d samples=%d",
                outputs[0].metadata["brorl_training_outcome"],
                rollout_id,
                len(turns),
                len(outputs),
            )
            return outputs

        _annotate_terminal_outcome(
            sample,
            status=result.status,
            error_kind=result.error_kind,
            training_outcome="completed",
        )
        turns = await state.proxy.finish_route(sid)
        return build_samples(
            sample=sample,
            turns=turns,
            reward=result.reward,
            tokenizer=state.tokenizer,
            export_style=cfg.export_style,
            discount_factor=cfg.discount_factor,
        )
    except RolloutAbortedByTrainer:
        # Raised pre-dispatch, from the 429 queue (nothing created server
        # side), or mid-wait (already cancelled, bounded) — in every case the
        # finally cancel must not fire again.
        got_terminal = True
        logger.info("[BroRL-TB2] rollout aborted by trainer (dynamic sampling) rollout_id=%s", rollout_id)
        return abort_sample(sample, "slime_dynamic_sampling_abort", tokenizer=state.tokenizer)
    except asyncio.TimeoutError:
        logger.warning("[BroRL-TB2] rollout timeout rollout_id=%s", rollout_id)
        return abort_sample(sample, "timeout", tokenizer=state.tokenizer)
    except Exception as exc:
        logger.error("[BroRL-TB2] rollout failed rollout_id=%s exc=%r\n%s", rollout_id, exc, traceback.format_exc())
        return abort_sample(sample, f"exception:{type(exc).__name__}", tokenizer=state.tokenizer)
    finally:
        async def _cancel_if_needed() -> None:
            if handle is not None and started and not got_terminal:
                await state.client.cancel(handle)

        async def _finish_route() -> None:
            await state.proxy.finish_route(sid)

        async def _deregister() -> None:
            await state.client.deregister_callback(rollout_id)

        async def _release() -> None:
            await safe_release(state.concurrency, permit)

        await _run_finally([_cancel_if_needed, _finish_route, _deregister, _release])
        logger.info("[BroRL-TB2] rollout_id=%s elapsed=%.2fs", rollout_id, time.monotonic() - t0)
