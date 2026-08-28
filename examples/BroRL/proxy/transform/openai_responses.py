from __future__ import annotations

import json
import time
from typing import Any

from .base import BaseTransformer, text_from_openai_response, tool_calls_from_openai_response


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("input_text") or item.get("output_text") or ""))
            else:
                parts.append(str(item))
        return "\n".join(x for x in parts if x)
    return "" if content is None else str(content)


def _json_string(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value if value is not None else {}, ensure_ascii=False)


class OpenAIResponsesTransformer(BaseTransformer):
    api_type = "openai_responses"

    def transform_request(self, body: dict[str, Any]) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        if body.get("instructions"):
            messages.append({"role": "system", "content": body["instructions"]})

        input_obj = body.get("input", "")
        if isinstance(input_obj, str):
            messages.append({"role": "user", "content": input_obj})
        elif isinstance(input_obj, list):
            messages.extend(self._items_to_messages(input_obj))
        elif input_obj:
            messages.append({"role": "user", "content": str(input_obj)})

        request = {
            "model": body.get("model", self.model_served),
            "messages": messages,
            "stream": bool(body.get("stream", False)),
        }
        if body.get("max_output_tokens") is not None:
            request["max_tokens"] = body["max_output_tokens"]
        for key in ("temperature", "top_p", "stop"):
            if key in body:
                request[key] = body[key]
        tools = self._convert_tools(body.get("tools"))
        if tools:
            request["tools"] = tools
            if body.get("tool_choice"):
                request["tool_choice"] = body["tool_choice"]
        return self._enhance_for_training(request)

    def _items_to_messages(self, items: list[Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                out.append({"role": "user", "content": str(item)})
                continue
            typ = item.get("type")
            if typ in {"message", "input_message"}:
                role = item.get("role") or "user"
                out.append({"role": role, "content": _content_to_text(item.get("content"))})
            elif typ == "function_call":
                call_id = item.get("call_id") or item.get("id") or f"call_{len(out)}"
                out.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": item.get("name") or "tool",
                            "arguments": item.get("arguments") or "{}",
                        },
                    }],
                })
            elif typ == "function_call_output":
                out.append({
                    "role": "tool",
                    "tool_call_id": item.get("call_id") or item.get("id") or "call_0",
                    "content": _content_to_text(item.get("output") or item.get("content")),
                })
            elif typ == "local_shell_call":
                call_id = item.get("call_id") or item.get("id") or f"call_{len(out)}"
                action = item.get("action") or {}
                command = action.get("command") if isinstance(action, dict) else action
                out.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "local_shell",
                            "arguments": _json_string({"command": command or ""}),
                        },
                    }],
                })
            else:
                out.append({"role": item.get("role", "user"), "content": _content_to_text(item.get("content") or item)})
        return out

    def _convert_tools(self, tools: Any) -> list[dict[str, Any]]:
        if not isinstance(tools, list):
            return []
        out: list[dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            if tool.get("type") == "function" and "function" in tool:
                out.append(tool)
                continue
            name = tool.get("name") or tool.get("function", {}).get("name")
            if not name:
                continue
            out.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.get("description", ""),
                    "parameters": tool.get("parameters") or tool.get("input_schema") or {},
                },
            })
        return out

    def transform_response(self, response: dict[str, Any], original_request: dict[str, Any]) -> dict[str, Any]:
        output: list[dict[str, Any]] = []
        text = text_from_openai_response(response)
        if text:
            output.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]})
        for call in tool_calls_from_openai_response(response):
            fn = call.get("function") or {}
            if fn.get("name") in {"shell", "execute", "run_command", "local_shell"}:
                output.append({
                    "type": "local_shell_call",
                    "id": call.get("id"),
                    "call_id": call.get("id"),
                    "status": "completed",
                    "action": {"type": "execute", "command": fn.get("arguments") or "{}"},
                })
            else:
                output.append({
                    "type": "function_call",
                    "id": call.get("id"),
                    "call_id": call.get("id"),
                    "name": fn.get("name"),
                    "arguments": fn.get("arguments") or "{}",
                    "status": "completed",
                })
        usage = response.get("usage") or {}
        return {
            "id": response.get("id", f"resp_{int(time.time())}"),
            "object": "response",
            "created_at": response.get("created", int(time.time())),
            "model": original_request.get("model") or response.get("model"),
            "output": output,
            "status": "completed",
            "usage": {
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
        }

    def stream_response(self, response: dict[str, Any], original_request: dict[str, Any]) -> str:
        event = {"type": "response.completed", "response": self.transform_response(response, original_request)}
        return f"event: response.completed\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
