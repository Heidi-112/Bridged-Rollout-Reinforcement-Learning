from __future__ import annotations

import json
from typing import Any

from .base import BaseTransformer, text_from_openai_response, tool_calls_from_openai_response


def _parts_to_text(parts: Any) -> str:
    if not isinstance(parts, list):
        return "" if parts is None else str(parts)
    out: list[str] = []
    for part in parts:
        if isinstance(part, dict):
            if "text" in part:
                out.append(str(part["text"]))
            elif "functionResponse" in part:
                out.append(json.dumps(part["functionResponse"], ensure_ascii=False))
            elif "functionCall" in part:
                out.append(json.dumps(part["functionCall"], ensure_ascii=False))
        else:
            out.append(str(part))
    return "\n".join(out)


class GoogleTransformer(BaseTransformer):
    api_type = "google"

    def transform_request(self, body: dict[str, Any]) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        system = body.get("systemInstruction")
        if isinstance(system, dict):
            messages.append({"role": "system", "content": _parts_to_text(system.get("parts"))})
        elif system:
            messages.append({"role": "system", "content": str(system)})

        for item in body.get("contents") or []:
            if not isinstance(item, dict):
                continue
            role = "assistant" if item.get("role") == "model" else "user"
            messages.append({"role": role, "content": _parts_to_text(item.get("parts"))})

        gen = body.get("generationConfig") or {}
        request = {
            "model": body.get("model", self.model_served),
            "messages": messages,
            "stream": bool(body.get("_streaming")),
        }
        if gen.get("maxOutputTokens") is not None:
            request["max_tokens"] = gen["maxOutputTokens"]
        if gen.get("temperature") is not None:
            request["temperature"] = gen["temperature"]
        if gen.get("topP") is not None:
            request["top_p"] = gen["topP"]
        if gen.get("stopSequences"):
            request["stop"] = gen["stopSequences"]
        tools = self._tools_to_openai(body.get("tools"))
        if tools:
            request["tools"] = tools
        return self._enhance_for_training(request)

    def _tools_to_openai(self, tools: Any) -> list[dict[str, Any]]:
        if not isinstance(tools, list):
            return []
        out: list[dict[str, Any]] = []
        for tool in tools:
            for decl in (tool or {}).get("functionDeclarations") or []:
                if not isinstance(decl, dict) or not decl.get("name"):
                    continue
                out.append({
                    "type": "function",
                    "function": {
                        "name": decl["name"],
                        "description": decl.get("description", ""),
                        "parameters": decl.get("parameters") or {},
                    },
                })
        return out

    def transform_response(self, response: dict[str, Any], original_request: dict[str, Any]) -> dict[str, Any]:
        parts: list[dict[str, Any]] = []
        text = text_from_openai_response(response)
        if text:
            parts.append({"text": text})
        for call in tool_calls_from_openai_response(response):
            fn = call.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {"raw": fn.get("arguments") or ""}
            parts.append({"functionCall": {"name": fn.get("name"), "args": args}})
        finish = (response.get("choices") or [{}])[0].get("finish_reason") or "STOP"
        return {
            "candidates": [{
                "content": {"role": "model", "parts": parts},
                "finishReason": str(finish).upper(),
            }],
            "usageMetadata": {
                "promptTokenCount": (response.get("usage") or {}).get("prompt_tokens", 0),
                "candidatesTokenCount": (response.get("usage") or {}).get("completion_tokens", 0),
                "totalTokenCount": (response.get("usage") or {}).get("total_tokens", 0),
            },
        }

    def stream_response(self, response: dict[str, Any], original_request: dict[str, Any]) -> str:
        return f"data: {json.dumps(self.transform_response(response, original_request), ensure_ascii=False)}\n\n"

