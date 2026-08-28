from __future__ import annotations

from BroRL.proxy.transform.openai_chat import OpenAIChatTransformer


def test_openai_chat_plain_generation_is_passthrough():
    body = {
        "model": "gpt-compat",
        "messages": [
            {"role": "system", "content": "You are a terminal agent."},
            {"role": "user", "content": '{"analysis":"x","commands":[]}'},
        ],
        "temperature": 0.7,
        "top_p": 0.9,
        "stop": ["</response>"],
        "max_tokens": 128,
        "presence_penalty": 0.1,
        "frequency_penalty": 0.2,
    }
    transformer = OpenAIChatTransformer(model_served="qwen3-served")

    out = transformer.transform_request(body)

    assert out["model"] == "qwen3-served"
    assert out["messages"] == body["messages"]
    assert out["temperature"] == 0.7
    assert out["top_p"] == 0.9
    assert out["stop"] == ["</response>"]
    assert out["max_tokens"] == 128
    assert out["presence_penalty"] == 0.1
    assert out["frequency_penalty"] == 0.2
    assert "tools" not in out
    assert out["stream"] is False


def test_openai_chat_tools_are_preserved_and_response_model_is_requested_model():
    body = {
        "model": "client-model",
        "messages": [{"role": "user", "content": "inspect repo"}],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
        "tool_choice": {"type": "function", "function": {"name": "bash"}},
    }
    response = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "qwen3-served",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "bash", "arguments": "{\"cmd\":\"ls\"}"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    transformer = OpenAIChatTransformer(model_served="qwen3-served")

    out = transformer.transform_request(body)
    back = transformer.transform_response(response, body)

    assert out["tools"] == body["tools"]
    assert out["tool_choice"] == body["tool_choice"]
    assert back["model"] == "client-model"
    assert back["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "bash"
