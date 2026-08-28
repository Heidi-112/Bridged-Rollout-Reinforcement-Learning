from __future__ import annotations

from BroRL.proxy.transform.anthropic import AnthropicTransformer


def test_anthropic_tool_use_and_tool_result_convert_to_openai_messages():
    body = {
        "model": "claude-client",
        "system": "You are a coding agent.",
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Need files."},
                    {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"cmd": "ls"}},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "a.py"}],
            },
        ],
        "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "tool", "name": "bash"},
    }
    transformer = AnthropicTransformer(model_served="qwen3-served")

    out = transformer.transform_request(body)

    assert out["model"] == "qwen3-served"
    assert out["messages"][0] == {"role": "system", "content": "You are a coding agent."}
    assert out["messages"][1]["role"] == "assistant"
    assert out["messages"][2]["tool_calls"][0]["id"] == "toolu_1"
    assert out["messages"][3] == {"role": "tool", "tool_call_id": "toolu_1", "content": "a.py"}
    assert out["tools"][0]["function"]["name"] == "bash"
    assert out["tool_choice"]["function"]["name"] == "bash"


def test_anthropic_response_roundtrips_tool_call():
    response = {
        "id": "chatcmpl-1",
        "model": "qwen3-served",
        "choices": [
            {
                "message": {
                    "content": "running",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "bash", "arguments": "{\"cmd\":\"pytest\"}"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4},
    }
    transformer = AnthropicTransformer(model_served="qwen3-served")

    out = transformer.transform_response(response, {"model": "claude-client"})

    assert out["model"] == "claude-client"
    assert out["stop_reason"] == "tool_use"
    assert out["content"][0] == {"type": "text", "text": "running"}
    assert out["content"][1]["type"] == "tool_use"
    assert out["content"][1]["input"] == {"cmd": "pytest"}
