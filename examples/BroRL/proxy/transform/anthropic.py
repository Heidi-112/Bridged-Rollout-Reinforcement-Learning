from __future__ import annotations

import json
import re
import time
from typing import Any

from .base import BaseTransformer, text_from_openai_response, tool_calls_from_openai_response

_CLAUDE_BILLING_LINE = re.compile(r"^.*(billing|subscription|usage).*claude.*$", re.IGNORECASE | re.MULTILINE)


def _block_text(block: Any) -> str:
    if isinstance(block, str):
        return block
    if isinstance(block, dict):
        if block.get("type") in {"text", "input_text"}:
            return str(block.get("text", ""))
        if "content" in block:
            return _content_text(block["content"])
    return "" if block is None else str(block)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return _CLAUDE_BILLING_LINE.sub("", content).strip()
    if isinstance(content, list):
        return "\n".join(_block_text(x) for x in content if _block_text(x))
    return "" if content is None else str(content)


class AnthropicTransformer(BaseTransformer):
    api_type = "anthropic"

    def transform_request(self, body: dict[str, Any]) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        if body.get("system"):
            messages.append({"role": "system", "content": _content_text(body["system"])})

        for msg in body.get("messages") or []:
            if not isinstance(msg, dict):
                continue
            messages.extend(self._message_to_openai(msg))

        request = {
            "model": body.get("model", self.model_served),
            "messages": messages,
            "stream": bool(body.get("stream", False)),
        }
        if body.get("max_tokens") is not None:
            request["max_tokens"] = body["max_tokens"]
        if body.get("stop_sequences"):
            request["stop"] = body["stop_sequences"]
        for key in ("temperature", "top_p", "top_k"):
            if key in body:
                request[key] = body[key]
        tools = self._tools_to_openai(body.get("tools"))
        if tools:
            request["tools"] = tools
            if body.get("tool_choice"):
                request["tool_choice"] = self._tool_choice_to_openai(body["tool_choice"])
        return self._enhance_for_training(request)

    def _message_to_openai(self, msg: dict[str, Any]) -> list[dict[str, Any]]:
        role = "assistant" if msg.get("role") == "assistant" else "user"
        content = msg.get("content")
        if not isinstance(content, list):
            return [{"role": role, "content": _content_text(content)}]

        out: list[dict[str, Any]] = []
        text_parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                text_parts.append(str(block))
                continue
            typ = block.get("type")
            if typ == "text":
                text_parts.append(str(block.get("text", "")))
            elif typ == "tool_use":
                if text_parts:
                    out.append({"role": role, "content": "\n".join(text_parts)})
                    text_parts = []
                out.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": block.get("id"),
                        "type": "function",
                        "function": {
                            "name": block.get("name") or "tool",
                            "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                        },
                    }],
                })
            elif typ == "tool_result":
                if text_parts:
                    out.append({"role": role, "content": "\n".join(text_parts)})
                    text_parts = []
                out.append({
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id") or block.get("id") or "call_0",
                    "content": _content_text(block.get("content")),
                })
        if text_parts:
            out.append({"role": role, "content": "\n".join(text_parts)})
        return out or [{"role": role, "content": ""}]

    def _tools_to_openai(self, tools: Any) -> list[dict[str, Any]]:
        if not isinstance(tools, list):
            return []
        out: list[dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool, dict) or not tool.get("name"):
                continue
            out.append({
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema") or tool.get("parameters") or {},
                },
            })
        return out

    def _tool_choice_to_openai(self, choice: Any) -> Any:
        if not isinstance(choice, dict):
            return choice
        if choice.get("type") in {"auto", "any"}:
            return "auto"
        if choice.get("type") == "tool" and choice.get("name"):
            return {"type": "function", "function": {"name": choice["name"]}}
        return "auto"

    def transform_response(self, response: dict[str, Any], original_request: dict[str, Any]) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        text = text_from_openai_response(response)
        if text:
            content.append({"type": "text", "text": text})
        for call in tool_calls_from_openai_response(response):
            fn = call.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {"raw": fn.get("arguments") or ""}
            content.append({"type": "tool_use", "id": call.get("id"), "name": fn.get("name"), "input": args})
        usage = response.get("usage") or {}
        finish = (response.get("choices") or [{}])[0].get("finish_reason") or "stop"
        return {
            "id": response.get("id", f"msg_{int(time.time())}"),
            "type": "message",
            "role": "assistant",
            "model": original_request.get("model") or response.get("model"),
            "content": content,
            "stop_reason": "tool_use" if finish == "tool_calls" else finish,
            "usage": {
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            },
        }

    def stream_response(self, response: dict[str, Any], original_request: dict[str, Any]) -> str:
        message = self.transform_response(response, original_request)
        return (
            "event: message_start\n"
            f"data: {json.dumps({'type': 'message_start', 'message': message}, ensure_ascii=False)}\n\n"
            "event: message_stop\n"
            "data: {\"type\":\"message_stop\"}\n\n"
        )

