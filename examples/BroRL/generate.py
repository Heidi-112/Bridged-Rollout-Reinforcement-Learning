from __future__ import annotations

import asyncio
import logging
import os
import secrets
import time
import traceback
import uuid
from collections.abc import Callable
from typing import Any

from slime.utils.misc import SingletonMeta
from slime.utils.processing_utils import load_tokenizer
from slime.utils.types import Sample

from .config import BroConfig
from .proxy.server import BroProxyServer
from .roll.client import RollClient, RolloutAbortedByTrainer, RolloutHandle, build_contract
from .roll.concurrency import make_concurrency, safe_release
from .roll.pool import RollServicePool
from .sample_builder import abort_sample, build_samples

logger = logging.getLogger(__name__)


def _task_id(sample: Sample) -> str:
    md = sample.metadata or {}
    for key in ("task_id", "instance_id", "id", "uid"):
        if md.get(key):
            return str(md[key])
    if sample.index is not None:
        return f"sample-{sample.index}"
    return uuid.uuid4().hex[:12]


def _sampling_defaults(args: Any, sampling_params: dict[str, Any]) -> dict[str, Any]:
    out = dict(sampling_params or {})
    if getattr(args, "rollout_max_response_len", None):
        out.setdefault("max_new_tokens", int(args.rollout_max_response_len))
    if getattr(args, "rollout_temperature", None) is not None:
        out.setdefault("temperature", float(args.rollout_temperature))
    return out


def _rollout_params(args: Any, sample: Sample, sampling_params: dict[str, Any]) -> dict[str, Any]:
    md = dict(sample.metadata or {})
    params = {
        "task": md,
        "prompt": sample.prompt,
        "sampling_params": dict(sampling_params or {}),
        "max_turns": int(os.getenv("BRO_ROLLOUT_MAX_TURNS", getattr(args, "rollout_max_turns", 0) or 0)),
        "dataset": os.getenv("BRO_DATASET", str(md.get("dataset") or md.get("data_source") or "")),
        "agent": os.getenv("BRO_AGENT", "roll-agent"),
    }
    for key in ("tools", "mcp", "runtime", "harness", "task_format"):
        if key in md:
            params[key] = md[key]
    return params


async def _noop() -> None:
    return None


async def _run_finally(steps) -> None:
    cancelled = False
    for step in steps:
        try:
            await step()
        except asyncio.CancelledError:
            cancelled = True
        except Exception:
            logger.warning("[BroRL] cleanup step failed:\n%s", traceback.format_exc())
    if cancelled:
        raise asyncio.CancelledError


class _State(metaclass=SingletonMeta):
    def __init__(self, args: Any) -> None:
        self.cfg = BroConfig.from_env(args)
        self.tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        self.proxy = BroProxyServer(cfg=self.cfg, tokenizer=self.tokenizer)
        self.pool = RollServicePool(self.cfg.roll_addrs)
        self.client = RollClient(self.cfg, proxy_root_url=self.proxy.root_url)
        self.concurrency = make_concurrency(self.cfg)
        logger.info(
            "[BroRL] proxy=%s sglang=%s connectivity=%s roll_addrs=%s",
            self.proxy.root_url,
            self.cfg.sglang_url,
            self.cfg.connectivity_mode,
            list(self.cfg.roll_addrs),
        )


def _slime_rollout_aborted(args: Any) -> bool:
    """True once slime's rollout loop entered abort() for this step.

    Only dynamic-sampling surplus rollouts can observe True while still in
    flight; without dynamic sampling every generate has returned before the
    flag flips. Imported lazily: the sglang rollout stack is unavailable in
    the golden-test environment, and inside a real rollout the GenerateState
    singleton already exists.
    """
    from slime.rollout.sglang_rollout import GenerateState

    return GenerateState(args).aborted


# Dynamic sampling: while a surplus rollout waits for its remote result, slime
# may fill the batch and flag abort. Poll the flag between wait slices; the
# total wait budget and the single trailing /status fallback are unchanged.
_ABORT_POLL_S = 30.0
_ABORT_CANCEL_TIMEOUT_S = 10.0


async def _wait_or_status_fallback(
    state: _State,
    sid: str,
    rollout_id: str,
    handle: RolloutHandle,
    *,
    timeout_s: float,
    abort_check: Callable[[], bool] | None = None,
):
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        slice_s = min(_ABORT_POLL_S, remaining) if abort_check is not None else remaining
        slice_start = time.monotonic()
        try:
            return await state.proxy.wait_for_finish(sid, timeout_s=slice_s)
        except asyncio.TimeoutError:
            if abort_check is None:
                # Legacy semantics: one full wait, then straight to the status
                # fallback — even if the wait raised before its own deadline.
                break
            if abort_check():
                # Best-effort bounded cancel; the caller must not cancel again.
                try:
                    await asyncio.wait_for(state.client.cancel(handle), timeout=_ABORT_CANCEL_TIMEOUT_S)
                except Exception:
                    logger.warning("[BroRL] best-effort cancel failed rollout_id=%s:\n%s", rollout_id, traceback.format_exc())
                raise RolloutAbortedByTrainer(rollout_id)
            # Defensive: an early TimeoutError (non-Event wait implementations)
            # must not turn this loop into a hot spin — sleep out the slice.
            shortfall = slice_s - (time.monotonic() - slice_start)
            if shortfall > 0:
                await asyncio.sleep(shortfall)
    try:
        status = await state.client.status(handle)
    except Exception:
        raise
    if status.get("status") in {"completed", "failed", "cancelled"}:
        return await state.proxy.mark_complete_from_status(
            sid,
            rollout_id=rollout_id,
            status=status["status"],
            reward=status.get("reward"),
            error_kind=status.get("error_kind"),
            cleanup_ok=status.get("cleanup_ok"),
            metrics=status.get("metrics") if isinstance(status.get("metrics"), dict) else {},
        )
    raise asyncio.TimeoutError


async def generate(
    args: Any,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> list[Sample]:
    del evaluation
    state = _State(args)
    cfg = state.cfg
    sid = secrets.token_urlsafe(32).rstrip("=")
    rollout_id = f"bro-{_task_id(sample)}-{uuid.uuid4().hex[:10]}"
    sample.session_id = sid

    permit = None
    handle: RolloutHandle | None = None
    started = False
    got_terminal = False
    t0 = time.monotonic()

    try:
        permit = await state.concurrency.acquire(rollout_id)
        deadline = time.monotonic() + cfg.rollout_timeout_s
        await state.proxy.register_route(
            sid,
            rollout_id,
            sampling_defaults=_sampling_defaults(args, sampling_params),
            max_context_tokens=cfg.max_context_tokens,
            ttl_s=cfg.active_session_ttl_s,
        )
        endpoint = state.pool.choose({"task_id": _task_id(sample)})
        handle = state.client.make_handle(endpoint, rollout_id)
        urls = await state.client.prepare_callback_route(sid, rollout_id, sid)
        timeout_s = deadline - time.monotonic() - cfg.relay_margin_s
        if timeout_s <= cfg.min_remote_timeout_s:
            raise asyncio.TimeoutError("rollout budget exhausted before dispatch")

        contract = build_contract(
            sid=sid,
            rollout_id=rollout_id,
            task_id=_task_id(sample),
            timeout_s=timeout_s,
            urls=urls,
            rollout_params=_rollout_params(args, sample, sampling_params),
            agent_access_mode=cfg.roll_agent_access_mode,
        )
        started = True
        await state.client.start_rollout(
            handle,
            contract,
            wait_deadline_mono=deadline - cfg.relay_margin_s - cfg.min_remote_timeout_s,
        )
        result = await _wait_or_status_fallback(
            state,
            sid,
            rollout_id,
            handle,
            timeout_s=max(1.0, deadline - time.monotonic()),
        )
        got_terminal = result.terminal
        if result.status != "completed":
            return abort_sample(sample, f"rollout_{result.status}:{result.error_kind or 'unknown'}", tokenizer=state.tokenizer)
        turns = await state.proxy.finish_route(sid)
        return build_samples(
            sample=sample,
            turns=turns,
            reward=result.reward,
            tokenizer=state.tokenizer,
            export_style=cfg.export_style,
            discount_factor=cfg.discount_factor,
        )
    except asyncio.TimeoutError:
        logger.warning("[BroRL] rollout timeout rollout_id=%s", rollout_id)
        return abort_sample(sample, "timeout", tokenizer=state.tokenizer)
    except Exception as exc:
        logger.error("[BroRL] rollout failed rollout_id=%s exc=%r\n%s", rollout_id, exc, traceback.format_exc())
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
        logger.info("[BroRL] rollout_id=%s elapsed=%.2fs", rollout_id, time.monotonic() - t0)
