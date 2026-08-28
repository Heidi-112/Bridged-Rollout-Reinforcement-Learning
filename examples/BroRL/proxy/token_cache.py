from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any

from slime.agent.adapters.common import strip_cache_control
from slime.agent.trajectory import TurnRecord


def stable_request_hash(payload: Any) -> str:
    raw = json.dumps(strip_cache_control(payload), sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


@dataclass
class CompletionRecord:
    """One normalized LLM completion cached for later training sample build.

    This implements the useful part of Polar's completion cache in BroRL form:
    keep original request, OpenAI-normalized request/response, and the exact
    ``TurnRecord`` produced by slime /generate.  We do not rely on SGLang's
    OpenAI token-id extension, avoiding decode/encode drift.
    """

    completion_id: str
    timestamp: float
    api_type: str
    request_key: str
    explicit_idempotency: bool
    original_request: dict[str, Any]
    transformed_request: dict[str, Any]
    openai_response: dict[str, Any]
    turn: TurnRecord
    model_requested: str = ""
    model_served: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TokenCache:
    completions: list[CompletionRecord] = field(default_factory=list)
    idempotency: dict[str, CompletionRecord] = field(default_factory=dict)

    def lookup(self, key: str | None) -> CompletionRecord | None:
        if not key:
            return None
        return self.idempotency.get(key)

    def append(
        self,
        *,
        api_type: str,
        request_key: str,
        explicit_idempotency: bool,
        original_request: dict[str, Any],
        transformed_request: dict[str, Any],
        openai_response: dict[str, Any],
        turn: TurnRecord,
        model_requested: str = "",
        model_served: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> CompletionRecord:
        rec = CompletionRecord(
            completion_id=f"brocmpl-{len(self.completions):06d}-{stable_request_hash([request_key, time.time()])}",
            timestamp=time.time(),
            api_type=api_type,
            request_key=request_key,
            explicit_idempotency=explicit_idempotency,
            original_request=dict(original_request),
            transformed_request=dict(transformed_request),
            openai_response=dict(openai_response),
            turn=turn,
            model_requested=str(model_requested or ""),
            model_served=str(model_served or ""),
            metadata=dict(metadata or {}),
        )
        self.completions.append(rec)
        if explicit_idempotency:
            self.idempotency[request_key] = rec
        return rec

    def turns(self) -> list[TurnRecord]:
        return [rec.turn for rec in self.completions]
