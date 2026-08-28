from __future__ import annotations

from BroRL.proxy.transform.openai_responses import OpenAIResponsesTransformer


def test_responses_function_call_and_output_convert_to_chat_messages():
    body = {
        "model": "codex-client",
        "instructions": "You are Codex.",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "fix bug"}]},
            {"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": "{\"cmd\":\"ls\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "a.py"},
            {"type": "local_shell_call", "call_id": "shell_1", "action": {"command": "pytest"}},
        ],
        "max_output_tokens": 32,
    }
    transformer = OpenAIResponsesTransformer(model_served="qwen3-served")

    out = transformer.transform_request(body)

    assert out["model"] == "qwen3-served"
    assert out["messages"][0] == {"role": "system", "content": "You are Codex."}
    assert out["messages"][1] == {"role": "user", "content": "fix bug"}
    assert out["messages"][2]["tool_calls"][0]["function"]["name"] == "bash"
    assert out["messages"][3] == {"role": "tool", "tool_call_id": "call_1", "content": "a.py"}
    assert out["messages"][4]["tool_calls"][0]["function"]["name"] == "local_shell"
    assert out["max_tokens"] == 32


def test_responses_response_roundtrips_text_function_and_local_shell():
    response = {
        "id": "chatcmpl-1",
        "created": 1,
        "model": "qwen3-served",
        "choices": [
            {
                "message": {
                    "content": "done",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "inspect", "arguments": "{}"}},
                        {"id": "call_2", "type": "function", "function": {"name": "shell", "arguments": "{\"cmd\":\"ls\"}"}},
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
    }
    transformer = OpenAIResponsesTransformer(model_served="qwen3-served")

    out = transformer.transform_response(response, {"model": "codex-client"})

    assert out["model"] == "codex-client"
    assert out["output"][0]["content"][0]["text"] == "done"
    assert out["output"][1]["type"] == "function_call"
    assert out["output"][2]["type"] == "local_shell_call"
    assert out["usage"]["total_tokens"] == 5
