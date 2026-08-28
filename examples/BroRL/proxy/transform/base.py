from __future__ import annotations

import copy
import os
from typing import Any


class BaseTransformer:
    api_type = "base"

    def __init__(self, *, model_served: str = "") -> None:
        self.model_served = model_served

    def transform_request(self, body: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def transform_response(self, response: dict[str, Any], original_request: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def stream_response(self, response: dict[str, Any], original_request: dict[str, Any]) -> str:
        return ""

    def _enhance_for_training(self, request: dict[str, Any]) -> dict[str, Any]:
        # Sync from current BroRL design: keep the training capture path open for
        # every vendor endpoint.  BroRL itself reads token ids/logprobs from
        # slime /generate, but the normalized request is also cached for audits.
        out = copy.deepcopy(request)
        if self.model_served:
            out["model"] = self.model_served
        out["logprobs"] = True
        # Sync from transformer upgrade plan: BroRL is non-streaming only.
        # ROLL-side local proxy may synthesize streams for agents, but BroRL
        # must only commit complete turns to token cache.
        out["stream"] = False
        if "qwen" in str(out.get("model", "")).lower():
            messages = out.get("messages") or []
            for msg in messages:
                if msg.get("role") == "developer":
                    msg["role"] = "system"
            out.setdefault("chat_template_kwargs", {})
            if "enable_thinking" not in out["chat_template_kwargs"]:
                raw = os.getenv("BRO_CHAT_TEMPLATE_ENABLE_THINKING", "0").strip().lower()
                out["chat_template_kwargs"]["enable_thinking"] = raw in {"1", "true", "yes", "on"}
        return out


def text_from_openai_response(response: dict[str, Any]) -> str:
    try:
        return str(response["choices"][0]["message"].get("content") or "")
    except (KeyError, IndexError, TypeError):
        return ""


def tool_calls_from_openai_response(response: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        return list(response["choices"][0]["message"].get("tool_calls") or [])
    except (KeyError, IndexError, TypeError):
        return []
