from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
import uuid
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp


def dumps(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def prompt(n_tokens: int) -> str:
    return " ".join(["prompt"] * max(0, n_tokens))


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return xs[idx]


@dataclass
class Result:
    wave: int
    index: int
    status: int
    latency_s: float
    response_chars: int
    error: str = ""


class JsonlLog:
    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fp = self.path.open("a", encoding="utf-8")

    def write(self, event: str, **fields: Any) -> None:
        self.fp.write(dumps({"ts": time.time(), "event": event, **fields}) + "\n")
        self.fp.flush()

    def close(self) -> None:
        self.fp.close()


async def post_json(
    session: aiohttp.ClientSession,
    url: str,
    body: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    async with session.post(url, json=body, headers=headers) as resp:
        try:
            data = await resp.json(content_type=None)
        except Exception:
            data = await resp.text()
        return resp.status, data


async def one_request(
    session: aiohttp.ClientSession,
    *,
    roll_proxy_url: str,
    sid: str,
    rollout_id: str,
    text: str,
    prompt_tokens: int,
    wave: int,
    index: int,
    timeout_s: float,
) -> Result:
    req_id = f"{rollout_id}:llm:{index}"
    body = {
        "model": "mock-qwen",
        "messages": [{"role": "user", "content": text}],
        "stream": False,
        "mock_prompt_tokens": prompt_tokens,
    }
    headers = {
        "Authorization": f"Bearer {sid}",
        "Idempotency-Key": req_id,
        "X-Bro-Rollout-Id": rollout_id,
        "Content-Type": "application/json",
    }
    t0 = time.perf_counter()
    try:
        async with session.post(
            f"{roll_proxy_url.rstrip('/')}/v1/chat/completions",
            json=body,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=timeout_s),
        ) as resp:
            raw = await resp.read()
            latency = time.perf_counter() - t0
            error = "" if resp.status < 400 else raw[:300].decode(errors="replace")
            return Result(wave, index, resp.status, latency, len(raw), error)
    except Exception as exc:
        return Result(wave, index, 0, time.perf_counter() - t0, 0, f"{type(exc).__name__}: {exc}")


def concurrency_at(elapsed: float, *, start: int, peak: int, ramp_s: float) -> int:
    if ramp_s <= 0 or elapsed >= ramp_s:
        return peak
    return max(1, int(round(start + (peak - start) * (elapsed / ramp_s))))


def wave_summary(results: list[Result], elapsed_s: float) -> dict[str, Any]:
    ok = [r for r in results if 200 <= r.status < 300]
    bad = [r for r in results if not (200 <= r.status < 300)]
    latencies = [r.latency_s for r in results]
    return {
        "requests": len(results),
        "success": len(ok),
        "failed": len(bad),
        "elapsed_s": round(elapsed_s, 3),
        "throughput_req_s": round(len(results) / elapsed_s, 3) if elapsed_s > 0 else 0,
        "latency_avg_s": round(statistics.mean(latencies), 3) if latencies else 0,
        "latency_p50_s": round(pct(latencies, 50), 3),
        "latency_p95_s": round(pct(latencies, 95), 3),
        "latency_p99_s": round(pct(latencies, 99), 3),
        "response_chars_avg": int(statistics.mean([r.response_chars for r in ok])) if ok else 0,
        "first_failures": [asdict(r) for r in bad[:5]],
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Sustained forward_request stress test.")
    parser.add_argument("--roll-proxy-url", default="http://127.0.0.1:8080")
    parser.add_argument("--a-base-url", required=True)
    parser.add_argument("--mock-bro-url", required=True)
    parser.add_argument("--duration-s", type=float, default=7200.0)
    parser.add_argument("--start-concurrency", type=int, default=100)
    parser.add_argument("--peak-concurrency", type=int, default=200)
    parser.add_argument("--ramp-fraction", type=float, default=0.1)
    parser.add_argument("--prompt-tokens", type=int, default=65536)
    parser.add_argument("--response-tokens", type=int, default=8192)
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument("--pause-s", type=float, default=0.0, help="Optional sleep between waves.")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--relay-session-id", default="")
    parser.add_argument("--session-api-key", default="")
    parser.add_argument("--log-jsonl", default="logs/sustained_stress.jsonl")
    parser.add_argument("--complete-each-wave", action="store_true")
    args = parser.parse_args()

    run_id = args.run_id or f"sustained-{uuid.uuid4().hex[:12]}"
    relay_session_id = args.relay_session_id or run_id
    sid = args.session_api_key or f"sid-{uuid.uuid4().hex}"
    text = prompt(args.prompt_tokens)
    ramp_s = max(0.0, args.duration_s * args.ramp_fraction)
    log = JsonlLog(args.log_jsonl)
    connector = aiohttp.TCPConnector(limit=max(args.peak_concurrency * 3, 256))
    timeout = aiohttp.ClientTimeout(total=args.timeout_s + 60)
    total_ok = 0
    total_failed = 0
    total_requests = 0
    all_latencies: list[float] = []

    try:
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            log.write(
                "run_start",
                run_id=run_id,
                relay_session_id=relay_session_id,
                duration_s=args.duration_s,
                start_concurrency=args.start_concurrency,
                peak_concurrency=args.peak_concurrency,
                ramp_s=ramp_s,
                prompt_tokens=args.prompt_tokens,
                response_tokens=args.response_tokens,
                prompt_chars=len(text),
            )
            print(f"[sustained] register relay session run_id={run_id}")
            status, data = await post_json(
                session,
                f"{args.a_base_url.rstrip('/')}/v1/session/register",
                {
                    "relay_session_id": relay_session_id,
                    "bro_base_url": args.mock_bro_url.rstrip("/"),
                    "session_api_key": sid,
                    "ttl_seconds": max(args.duration_s + args.timeout_s * 2, 1800),
                },
            )
            log.write("register", status=status, body=data)
            if status >= 400:
                raise SystemExit(f"register failed status={status} body={data}")

            print("[sustained] configure roll local proxy")
            status, data = await post_json(
                session,
                f"{args.roll_proxy_url.rstrip('/')}/session/configure",
                {"session_api_key": sid, "relay_session_id": relay_session_id},
            )
            log.write("configure", status=status, body=data)
            if status >= 400:
                raise SystemExit(f"configure failed status={status} body={data}")

            started = time.monotonic()
            wave = 0
            while True:
                elapsed = time.monotonic() - started
                if elapsed >= args.duration_s:
                    break
                wave += 1
                conc = concurrency_at(
                    elapsed,
                    start=args.start_concurrency,
                    peak=args.peak_concurrency,
                    ramp_s=ramp_s,
                )
                requests = conc
                rollout_id = f"{run_id}-w{wave:05d}"
                log.write("wave_start", wave=wave, elapsed_s=round(elapsed, 3), concurrency=conc, requests=requests, rollout_id=rollout_id)
                print(f"[sustained] wave={wave} concurrency={conc} requests={requests} elapsed={elapsed:.1f}s")
                sem = asyncio.Semaphore(conc)

                async def guarded(i: int) -> Result:
                    async with sem:
                        return await one_request(
                            session,
                            roll_proxy_url=args.roll_proxy_url,
                            sid=sid,
                            rollout_id=rollout_id,
                            text=text,
                            prompt_tokens=args.prompt_tokens,
                            wave=wave,
                            index=i,
                            timeout_s=args.timeout_s,
                        )

                t0 = time.perf_counter()
                results = await asyncio.gather(*(guarded(i) for i in range(requests)))
                wave_elapsed = time.perf_counter() - t0
                summary = wave_summary(results, wave_elapsed)
                total_requests += summary["requests"]
                total_ok += summary["success"]
                total_failed += summary["failed"]
                all_latencies.extend([r.latency_s for r in results])
                log.write("wave_summary", wave=wave, rollout_id=rollout_id, concurrency=conc, **summary)
                print("[sustained] wave_summary", dumps({k: v for k, v in summary.items() if k != "first_failures"}))
                if summary["failed"]:
                    print("[sustained] first_failures", dumps(summary["first_failures"]))

                if args.complete_each_wave:
                    c_status, c_data = await post_json(
                        session,
                        f"{args.roll_proxy_url.rstrip('/')}/rl/complete",
                        {"rollout_id": rollout_id, "status": "completed", "reward": 1.0},
                        headers={"Authorization": f"Bearer {sid}"},
                    )
                    log.write("complete_enqueue", wave=wave, rollout_id=rollout_id, status=c_status, body=c_data)
                    print("[sustained] complete_enqueue", dumps({"wave": wave, "status": c_status, "body": c_data}))

                if args.pause_s > 0:
                    await asyncio.sleep(args.pause_s)

            run_elapsed = time.monotonic() - started
            run_summary = {
                "run_id": run_id,
                "waves": wave,
                "requests": total_requests,
                "success": total_ok,
                "failed": total_failed,
                "elapsed_s": round(run_elapsed, 3),
                "throughput_req_s": round(total_requests / run_elapsed, 3) if run_elapsed > 0 else 0,
                "latency_avg_s": round(statistics.mean(all_latencies), 3) if all_latencies else 0,
                "latency_p50_s": round(pct(all_latencies, 50), 3),
                "latency_p95_s": round(pct(all_latencies, 95), 3),
                "latency_p99_s": round(pct(all_latencies, 99), 3),
            }
            log.write("run_summary", **run_summary)
            print("[sustained] run_summary", json.dumps(run_summary, ensure_ascii=False, indent=2))
            if total_failed:
                raise SystemExit(1)
    finally:
        log.close()


if __name__ == "__main__":
    asyncio.run(main())
