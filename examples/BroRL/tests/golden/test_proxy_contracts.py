from __future__ import annotations

import asyncio
import os

import aiohttp
from aiohttp import web

from BroRL.config import BroConfig
from BroRL.proxy.server import BroProxyServer


class TinyTokenizer:
    def apply_chat_template(self, messages, tools=None, tokenize=True, add_generation_prompt=True):
        text = "".join(f"{m.get('role', '')}:{m.get('content', '')}\n" for m in messages)
        if tools:
            text += "tools:" + ",".join(t["function"]["name"] for t in tools) + "\n"
        if add_generation_prompt:
            text += "assistant:"
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


async def _fake_sglang_app(output_text: str = "OK"):
    calls = {"generate": 0}

    async def generate(request):
        calls["generate"] += 1
        out = [ord(c) for c in output_text]
        return web.json_response({
            "text": output_text,
            "meta_info": {
                "output_token_logprobs": [[-0.1, x] for x in out],
                "finish_reason": {"type": "stop"},
            },
        })

    app = web.Application()
    app.router.add_post("/generate", generate)
    app.router.add_post("/abort_request", lambda request: web.json_response({"ok": True}))
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}", calls


async def _blocking_fake_sglang_app(entered: asyncio.Event, release: asyncio.Event):
    calls = {"generate": 0}

    async def generate(request):
        calls["generate"] += 1
        entered.set()
        await release.wait()
        out = [ord(char) for char in "LATE"]
        return web.json_response({
            "text": "LATE",
            "meta_info": {
                "output_token_logprobs": [[-0.1, token_id] for token_id in out],
                "finish_reason": {"type": "stop"},
            },
        })

    app = web.Application()
    app.router.add_post("/generate", generate)
    app.router.add_post("/abort_request", lambda request: web.json_response({"ok": True}))
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}", calls


async def _proxy(sglang_url: str) -> BroProxyServer:
    os.environ["BRO_CONNECTIVITY_MODE"] = "direct"
    os.environ["BRO_ROLL_AGENT_ACCESS_MODE"] = "direct_proxy"
    os.environ["BRO_ROLL_ADDRS"] = "http://roll.example.invalid"
    os.environ["BRO_SGLANG_URL"] = sglang_url
    cfg = BroConfig.from_env(None)
    proxy = BroProxyServer(cfg=cfg, tokenizer=TinyTokenizer())
    await proxy.register_route(
        "golden-session",
        "golden-rollout",
        sampling_defaults={"max_new_tokens": 2},
        max_context_tokens=2048,
        ttl_s=60,
    )
    return proxy


def test_proxy_streaming_disabled_does_not_call_generate():
    async def main():
        runner, sglang_url, calls = await _fake_sglang_app()
        proxy = await _proxy(sglang_url)
        try:
            async with aiohttp.ClientSession() as session:
                payload = {
                    "model": "qwen3-smoke",
                    "messages": [{"role": "user", "content": "ping"}],
                    "stream": True,
                }
                headers = {"Authorization": "Bearer golden-session", "Idempotency-Key": "stream-1"}
                async with session.post(f"{proxy.root_url}/v1/chat/completions", json=payload, headers=headers) as resp:
                    text = await resp.text()
                    assert resp.status == 400, text
            assert calls["generate"] == 0
            assert await proxy.finish_route("golden-session") == []
        finally:
            proxy.stop()
            await runner.cleanup()

    asyncio.run(main())


def test_proxy_parses_generated_tool_call_for_anthropic_response():
    async def main():
        tool_text = "<tool_call><function=bash><parameter=cmd>pytest</parameter></function></tool_call>"
        runner, sglang_url, _calls = await _fake_sglang_app(tool_text)
        proxy = await _proxy(sglang_url)
        try:
            payload = {
                "model": "claude-client",
                "messages": [{"role": "user", "content": "run tests"}],
                "tools": [{"name": "bash", "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}}}],
            }
            headers = {"Authorization": "Bearer golden-session", "Idempotency-Key": "tool-turn-1"}
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{proxy.root_url}/v1/messages", json=payload, headers=headers) as resp:
                    data = await resp.json()
                    assert resp.status == 200, data
                    assert data["stop_reason"] == "tool_use"
                    assert data["content"][0]["type"] == "tool_use"
                    assert data["content"][0]["name"] == "bash"
                    assert data["content"][0]["input"] == {"cmd": "pytest"}
        finally:
            proxy.stop()
            await runner.cleanup()

    asyncio.run(main())


def test_proxy_explicit_idempotency_replays_without_second_turn():
    async def main():
        runner, sglang_url, calls = await _fake_sglang_app()
        proxy = await _proxy(sglang_url)
        try:
            async with aiohttp.ClientSession() as session:
                payload = {"model": "qwen3-smoke", "messages": [{"role": "user", "content": "ping"}]}
                headers = {
                    "Authorization": "Bearer golden-session",
                    "Idempotency-Key": "same-business-request",
                    "X-Bro-Harness-Type": "terminal_bench",
                    "X-Bro-Agent-Family": "harbor",
                }
                for _ in range(2):
                    async with session.post(f"{proxy.root_url}/v1/chat/completions", json=payload, headers=headers) as resp:
                        data = await resp.json()
                        assert resp.status == 200, data
                        assert data["choices"][0]["message"]["content"] == "OK"
            turns = await proxy.finish_route("golden-session")
            assert calls["generate"] == 1
            assert len(turns) == 1
        finally:
            proxy.stop()
            await runner.cleanup()

    asyncio.run(main())


def test_finish_route_returns_snapshot_and_rejects_new_requests():
    async def main():
        runner, sglang_url, _calls = await _fake_sglang_app()
        proxy = await _proxy(sglang_url)
        try:
            payload = {"model": "qwen3-smoke", "messages": [{"role": "user", "content": "ping"}]}
            headers = {"Authorization": "Bearer golden-session", "Idempotency-Key": "snapshot-turn"}
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{proxy.root_url}/v1/chat/completions", json=payload, headers=headers) as resp:
                    assert resp.status == 200, await resp.text()

                state = proxy.registry.get("golden-session")
                assert state is not None
                turns = await proxy.finish_route("golden-session")
                assert len(turns) == 1
                turns.clear()
                assert len(state.token_cache.turns()) == 1

                async with session.post(f"{proxy.root_url}/v1/chat/completions", json=payload, headers=headers) as resp:
                    assert resp.status == 401, await resp.text()
        finally:
            proxy.stop()
            await runner.cleanup()

    asyncio.run(main())


def test_inflight_completion_after_finish_route_is_not_cached():
    async def main():
        entered = asyncio.Event()
        release = asyncio.Event()
        runner, sglang_url, calls = await _blocking_fake_sglang_app(entered, release)
        proxy = await _proxy(sglang_url)
        try:
            payload = {"model": "qwen3-smoke", "messages": [{"role": "user", "content": "ping"}]}
            headers = {"Authorization": "Bearer golden-session", "Idempotency-Key": "late-turn"}
            state = proxy.registry.get("golden-session")
            assert state is not None

            async with aiohttp.ClientSession() as session:
                async def request_once():
                    async with session.post(
                        f"{proxy.root_url}/v1/chat/completions", json=payload, headers=headers
                    ) as resp:
                        return resp.status, await resp.text()

                request_task = asyncio.create_task(request_once())
                await asyncio.wait_for(entered.wait(), timeout=5)
                assert await proxy.finish_route("golden-session") == []
                assert state.closed is True
                release.set()
                status, text = await asyncio.wait_for(request_task, timeout=5)

            assert status == 410, text
            assert calls["generate"] == 1
            assert state.token_cache.turns() == []
        finally:
            release.set()
            proxy.stop()
            await runner.cleanup()

    asyncio.run(main())


def test_complete_retry_after_session_pop_replays_ack():
    async def main():
        runner, sglang_url, _calls = await _fake_sglang_app()
        proxy = await _proxy(sglang_url)
        try:
            payload = {"rollout_id": "golden-rollout", "status": "completed", "reward": 1.0}
            headers = {
                "Authorization": "Bearer golden-session",
                "Idempotency-Key": "golden-rollout:complete",
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{proxy.root_url}/rl/complete", json=payload, headers=headers) as resp:
                    first = await resp.json()
                    assert resp.status == 200, first
                    assert first == {"ok": True, "status": "completed", "rollout_id": "golden-rollout"}

                await proxy.finish_route("golden-session")

                async with session.post(f"{proxy.root_url}/rl/complete", json=payload, headers=headers) as resp:
                    replay = await resp.json()
                    assert resp.status == 200, replay
                    assert replay == first
        finally:
            proxy.stop()
            await runner.cleanup()

    asyncio.run(main())


def test_complete_ack_rejects_wrong_sid_or_rollout_id():
    async def main():
        runner, sglang_url, _calls = await _fake_sglang_app()
        proxy = await _proxy(sglang_url)
        try:
            payload = {"rollout_id": "golden-rollout", "status": "completed", "reward": 1.0}
            headers = {
                "Authorization": "Bearer golden-session",
                "Idempotency-Key": "golden-rollout:complete",
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{proxy.root_url}/rl/complete", json=payload, headers=headers) as resp:
                    assert resp.status == 200, await resp.text()

                bad_sid_headers = {
                    "Authorization": "Bearer other-session",
                    "Idempotency-Key": "golden-rollout:complete",
                }
                async with session.post(f"{proxy.root_url}/rl/complete", json=payload, headers=bad_sid_headers) as resp:
                    text = await resp.text()
                    assert resp.status == 409, text

                bad_rollout_payload = {"rollout_id": "other-rollout", "status": "completed", "reward": 1.0}
                bad_rollout_headers = {
                    "Authorization": "Bearer golden-session",
                    "Idempotency-Key": "golden-rollout:complete",
                }
                async with session.post(
                    f"{proxy.root_url}/rl/complete",
                    json=bad_rollout_payload,
                    headers=bad_rollout_headers,
                ) as resp:
                    text = await resp.text()
                    assert resp.status == 409, text
        finally:
            proxy.stop()
            await runner.cleanup()

    asyncio.run(main())


def test_complete_requires_explicit_idempotency_key():
    async def main():
        runner, sglang_url, _calls = await _fake_sglang_app()
        proxy = await _proxy(sglang_url)
        try:
            payload = {"rollout_id": "golden-rollout", "status": "completed", "reward": 1.0}
            headers = {"Authorization": "Bearer golden-session"}
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{proxy.root_url}/rl/complete", json=payload, headers=headers) as resp:
                    text = await resp.text()
                    assert resp.status == 400, text
        finally:
            proxy.stop()
            await runner.cleanup()

    asyncio.run(main())


def test_complete_ack_gc_expires_old_entries():
    async def main():
        runner, sglang_url, _calls = await _fake_sglang_app()
        proxy = await _proxy(sglang_url)
        proxy.registry.complete_ack_ttl_s = 0.01
        try:
            payload = {"rollout_id": "golden-rollout", "status": "completed", "reward": 1.0}
            headers = {
                "Authorization": "Bearer golden-session",
                "Idempotency-Key": "golden-rollout:complete",
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(f"{proxy.root_url}/rl/complete", json=payload, headers=headers) as resp:
                    assert resp.status == 200, await resp.text()

                await asyncio.sleep(0.02)
                proxy.registry.gc()
                await proxy.finish_route("golden-session")

                async with session.post(f"{proxy.root_url}/rl/complete", json=payload, headers=headers) as resp:
                    text = await resp.text()
                    assert resp.status == 410, text
        finally:
            proxy.stop()
            await runner.cleanup()

    asyncio.run(main())
