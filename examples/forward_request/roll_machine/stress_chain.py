from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
import uuid
from dataclasses import dataclass
from typing import Any

import aiohttp


def _prompt(n_tokens: int) -> str:
    return " ".join(["prompt"] * max(0, n_tokens))


@dataclass
class Result:
    index: int
    status: int
    latency_s: float
    response_chars: int
    error: str = ""


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(round((p / 100.0) * (len(values) - 1)))))
    return values[idx]


async def _post_json(session: aiohttp.ClientSession, url: str, body: dict[str, Any], headers: dict[str, str] | None = None) -> tuple[int, Any]:
    async with session.post(url, json=body, headers=headers) as resp:
        try:
            data = await resp.json(content_type=None)
        except Exception:
            data = await resp.text()
        return resp.status, data


async def _one(
    session: aiohttp.ClientSession,
    *,
    roll_proxy_url: str,
    sid: str,
    rollout_id: str,
    prompt: str,
    prompt_tokens: int,
    index: int,
    timeout_s: float,
) -> Result:
    idem = f"{rollout_id}:llm:{index}"
    body = {
        "model": "mock-qwen",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "mock_prompt_tokens": prompt_tokens,
    }
    headers = {
        "Authorization": f"Bearer {sid}",
        "Idempotency-Key": idem,
        "X-Bro-Rollout-Id": rollout_id,
        "Content-Type": "application/json",
    }
    t0 = time.perf_counter()
    try:
        async with session.post(f"{roll_proxy_url.rstrip('/')}/v1/chat/completions", json=body, headers=headers, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            raw = await resp.read()
            latency = time.perf_counter() - t0
            return Result(index=index, status=resp.status, latency_s=latency, response_chars=len(raw), error="" if resp.status < 400 else raw[:300].decode(errors="replace"))
    except Exception as exc:
        return Result(index=index, status=0, latency_s=time.perf_counter() - t0, response_chars=0, error=f"{type(exc).__name__}: {exc}")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Stress test roll -> A -> B -> mock BroRL forward_request chain.")
    parser.add_argument("--roll-proxy-url", default="http://127.0.0.1:8080")
    parser.add_argument("--a-base-url", required=True, help="A ingress base, e.g. http://a-ingress.example.invalid:8099/brorl")
    parser.add_argument("--mock-bro-url", required=True, help="Mock BroRL base URL as B can reach it, e.g. http://mock-bro.example.invalid:18080")
    parser.add_argument("--concurrency", type=int, default=100)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--prompt-tokens", type=int, default=65536)
    parser.add_argument("--response-tokens", type=int, default=8192, help="For reporting; actual response length is controlled by mock BroRL env.")
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument("--relay-session-id", default="")
    parser.add_argument("--session-api-key", default="")
    parser.add_argument("--rollout-id", default="")
    parser.add_argument("--complete", action="store_true", help="Also test /rl/complete through roll proxy outbox.")
    args = parser.parse_args()

    rollout_id = args.rollout_id or f"stress-{uuid.uuid4().hex[:12]}"
    relay_session_id = args.relay_session_id or rollout_id
    sid = args.session_api_key or f"sid-{uuid.uuid4().hex}"
    prompt = _prompt(args.prompt_tokens)
    connector = aiohttp.TCPConnector(limit=max(args.concurrency * 2, 128))
    timeout = aiohttp.ClientTimeout(total=args.timeout_s + 60)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        print("[stress] register relay session via A")
        status, data = await _post_json(
            session,
            f"{args.a_base_url.rstrip('/')}/v1/session/register",
            {
                "relay_session_id": relay_session_id,
                "bro_base_url": args.mock_bro_url.rstrip("/"),
                "session_api_key": sid,
                "ttl_seconds": max(args.timeout_s * 2, 1800),
            },
        )
        if status >= 400:
            raise SystemExit(f"register failed status={status} body={data}")

        print("[stress] configure roll local proxy")
        status, data = await _post_json(
            session,
            f"{args.roll_proxy_url.rstrip('/')}/session/configure",
            {"session_api_key": sid, "relay_session_id": relay_session_id},
        )
        if status >= 400:
            raise SystemExit(f"configure failed status={status} body={data}")

        sem = asyncio.Semaphore(args.concurrency)

        async def guarded(i: int) -> Result:
            async with sem:
                return await _one(
                    session,
                    roll_proxy_url=args.roll_proxy_url,
                    sid=sid,
                    rollout_id=rollout_id,
                    prompt=prompt,
                    prompt_tokens=args.prompt_tokens,
                    index=i,
                    timeout_s=args.timeout_s,
                )

        print(
            "[stress] start",
            json.dumps(
                {
                    "requests": args.requests,
                    "concurrency": args.concurrency,
                    "prompt_tokens": args.prompt_tokens,
                    "response_tokens_expected": args.response_tokens,
                    "rollout_id": rollout_id,
                    "relay_session_id": relay_session_id,
                    "prompt_chars": len(prompt),
                },
                ensure_ascii=False,
            ),
        )
        t0 = time.perf_counter()
        results = await asyncio.gather(*(guarded(i) for i in range(args.requests)))
        elapsed = time.perf_counter() - t0

        ok = [r for r in results if 200 <= r.status < 300]
        bad = [r for r in results if not (200 <= r.status < 300)]
        latencies = [r.latency_s for r in results]
        summary = {
            "requests": len(results),
            "success": len(ok),
            "failed": len(bad),
            "elapsed_s": round(elapsed, 3),
            "throughput_req_s": round(len(results) / elapsed, 3) if elapsed > 0 else 0,
            "latency_avg_s": round(statistics.mean(latencies), 3) if latencies else 0,
            "latency_p50_s": round(_pct(latencies, 50), 3),
            "latency_p95_s": round(_pct(latencies, 95), 3),
            "latency_p99_s": round(_pct(latencies, 99), 3),
            "response_chars_avg": int(statistics.mean([r.response_chars for r in ok])) if ok else 0,
        }
        print("[stress] summary", json.dumps(summary, ensure_ascii=False, indent=2))
        if bad:
            print("[stress] first failures", json.dumps([r.__dict__ for r in bad[:5]], ensure_ascii=False, indent=2))

        if args.complete:
            print("[stress] test /rl/complete")
            status, data = await _post_json(
                session,
                f"{args.roll_proxy_url.rstrip('/')}/rl/complete",
                {"rollout_id": rollout_id, "status": "completed", "reward": 1.0},
                headers={"Authorization": f"Bearer {sid}"},
            )
            print("[stress] complete enqueue", json.dumps({"status": status, "body": data}, ensure_ascii=False))
            if status >= 400:
                raise SystemExit(2)

        if bad:
            raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
