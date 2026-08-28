from __future__ import annotations

import json
from typing import Any

from .base import BaseTransformer


class OpenAIChatTransformer(BaseTransformer):
    api_type = "openai_chat"

    def transform_request(self, body: dict[str, Any]) -> dict[str, Any]:
        request = dict(body)
        # Sync from transformer upgrade plan: OpenAI Chat is the conservative
        # passthrough path for Harbor and SWE-Agent scaffold. Preserve explicit
        # tools/tool_choice and sampling fields, but do not inject prompts/tools
        # or repair JSON/XML/ReAct text.
        return self._enhance_for_training(request)

    def transform_response(self, response: dict[str, Any], original_request: dict[str, Any]) -> dict[str, Any]:
        out = dict(response)
        if original_request.get("model"):
            out["model"] = original_request["model"]
        return out

    def stream_response(self, response: dict[str, Any], original_request: dict[str, Any]) -> str:
        model = original_request.get("model") or response.get("model")
        choice = (response.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        chunk = {
            "id": response.get("id"),
            "object": "chat.completion.chunk",
            "created": response.get("created"),
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": msg.get("content") or ""}}],
        }
        done = {
            "id": response.get("id"),
            "object": "chat.completion.chunk",
            "created": response.get("created"),
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason", "stop")}],
        }
        return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\ndata: {json.dumps(done)}\n\ndata: [DONE]\n\n"
