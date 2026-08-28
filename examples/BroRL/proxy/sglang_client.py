from __future__ import annotations

import logging
from typing import Any

from slime.agent.adapters.common import SGLANG_URL_KEY, call_sglang_generate
from slime.agent.trajectory import TurnRecord

logger = logging.getLogger(__name__)


def render_chat_prompt_ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> list[int]:
    """Render OpenAI-style messages to token ids with tokenizer fallback.

    This is BroRL's route-A token capture: tokenize locally, call slime
    ``/generate`` by ids, and cache the exact prompt/output ids.  It is the
    key difference from Polar's route-B SGLang OpenAI-token extension.
    """

    try:
        enc = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=True,
            **dict(chat_template_kwargs or {}),
        )
    except TypeError:
        enc = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    ids = enc["input_ids"] if hasattr(enc, "__getitem__") and "input_ids" in enc else enc
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    return list(ids)


async def generate_turn(
    *,
    prompt_ids: list[int],
    session: Any,
    body: dict[str, Any],
    app: Any,
    sid: str,
) -> TurnRecord:
    return await call_sglang_generate(
        prompt_ids,
        session,
        body,
        app,
        max_token_keys=("max_tokens", "max_output_tokens"),
        stop_keys=("stop", "stop_sequences"),
        log_prefix=f"BroRL sid={sid[:8]}",
        logger=logger,
        session_id=sid,
    )


def install_sglang_url(app: Any, url: str) -> None:
    app[SGLANG_URL_KEY] = url.rstrip("/")
