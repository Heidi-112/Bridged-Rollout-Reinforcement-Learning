"""Pure rollout smoke for ROLL_harbor_server.

This test intentionally mocks the tested roll_machine local proxy instead of
mocking BroRL directly.  The ROLL server must only talk to the local proxy.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


class MockLocalProxy(BaseHTTPRequestHandler):
    configured = threading.Event()
    completed = threading.Event()
    seen: list[dict[str, object]] = []

    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path == "/healthz":
            self._send({"ok": True})
            return
        self._send({"error": "not_found"}, status=404)

    def do_POST(self):
        body = self._read_json()
        if self.path == "/session/configure":
            assert body["session_api_key"] == "smoke-key"
            assert body["backend_mode"] == "direct"
            assert body["bro_base_url"] == "http://broproxy.example.invalid"
            MockLocalProxy.configured.set()
            MockLocalProxy.seen.append({"path": self.path, "body": body})
            self._send({"ok": True})
            return

        if self.path == "/v1/chat/completions":
            assert self.headers.get("Authorization") == "Bearer smoke-key"
            assert self.headers.get("Idempotency-Key") == "smoke-harbor:llm:0"
            assert body.get("stream") is False
            MockLocalProxy.seen.append({"path": self.path, "body": body})
            self._send({"choices": [{"message": {"role": "assistant", "content": "ok"}}]})
            return

        if self.path == "/rl/complete":
            assert self.headers.get("Authorization") == "Bearer smoke-key"
            assert self.headers.get("Idempotency-Key") == "smoke-harbor:complete"
            assert body["rollout_id"] == "smoke-harbor"
            assert body["status"] == "completed"
            MockLocalProxy.seen.append({"path": self.path, "body": body})
            MockLocalProxy.completed.set()
            self._send({"queued": True})
            return

        if self.path == "/session/close":
            assert body["session_api_key"] == "smoke-key"
            MockLocalProxy.seen.append({"path": self.path, "body": body})
            self._send({"closed": True})
            return

        self._send({"error": "not_found"}, status=404)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8")) if raw else {}

    def _send(self, body, status=200):
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def post(url: str, body: dict, *, headers: dict[str, str] | None = None, timeout: float = 10) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get(url: str, *, timeout: float = 10) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_health(url: str, deadline_s: float = 10) -> None:
    deadline = time.time() + deadline_s
    while time.time() < deadline:
        try:
            if get(f"{url}/healthz", timeout=1).get("ok"):
                return
        except (OSError, urllib.error.URLError):
            time.sleep(0.1)
    raise RuntimeError(f"server did not become healthy: {url}")


def wait_status(url: str, rollout_id: str, deadline_s: float = 5) -> dict:
    deadline = time.time() + deadline_s
    last: dict | None = None
    while time.time() < deadline:
        last = get(f"{url}/rollout/{rollout_id}/status")
        if last.get("status") == "completed" and last.get("complete_queued") is True:
            return last
        time.sleep(0.05)
    raise AssertionError(last)


if __name__ == "__main__":
    proxy_port = free_port()
    server_port = free_port()
    proxy = ThreadingHTTPServer(("127.0.0.1", proxy_port), MockLocalProxy)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()

    server_path = Path(__file__).resolve().parents[1] / "server.py"
    env = dict(os.environ)
    env.update(
        {
            "ROLL_LOCAL_PROXY_URL": f"http://127.0.0.1:{proxy_port}",
            "ROLL_DEFAULT_REWARD": "1.0",
            "ROLL_ENABLE_PURE_SMOKE": "1",
        }
    )
    proc = subprocess.Popen(
        [sys.executable, str(server_path), "--host", "127.0.0.1", "--port", str(server_port), "--max-concurrent", "2"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{server_port}"
    try:
        wait_health(base)
        contract = {
            "rollout_id": "smoke-harbor",
            "task_id": "terminal-smoke",
            "timeout_s": 60,
            "proxy_root_url": "http://broproxy.example.invalid",
            "control_base_url": "http://broproxy.example.invalid",
            "inference_base_urls": {"openai": "http://broproxy.example.invalid/v1"},
            "session_api_key": "smoke-key",
            "roll_proxy_required": True,
            "agent_access_mode": "direct_proxy",
            "roll_proxy_backend": {
                "mode": "direct",
                "bro_base_url": "http://broproxy.example.invalid",
                "session_api_key": "smoke-key",
            },
            "idempotency_key": "smoke-harbor:start",
            "rollout_params": {"model": "qwen3-8b", "dataset": "terminal-bench", "agent": "qwen-coder"},
        }
        start = post(base + "/rollout/start", contract, headers={"Idempotency-Key": "smoke-harbor:start"})
        assert start["rollout_id"] == "smoke-harbor", start
        assert MockLocalProxy.configured.wait(5)
        assert MockLocalProxy.completed.wait(10)
        status = wait_status(base, "smoke-harbor")
        assert [x["path"] for x in MockLocalProxy.seen] == [
            "/session/configure",
            "/v1/chat/completions",
            "/rl/complete",
            "/session/close",
        ]
        print("ok")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        proxy.shutdown()
