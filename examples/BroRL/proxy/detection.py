from __future__ import annotations

from enum import StrEnum
from typing import Any


class APIType(StrEnum):
    ANTHROPIC = "anthropic"
    OPENAI_CHAT = "openai_chat"
    OPENAI_RESPONSES = "openai_responses"
    GOOGLE = "google"


def detect_api(path: str, headers: dict[str, str], body: dict[str, Any]) -> APIType:
    lowered = "/" + path.strip("/").lower()
    if "/v1/messages" in lowered:
        return APIType.ANTHROPIC
    if "/v1/chat/completions" in lowered:
        return APIType.OPENAI_CHAT
    if "/v1/responses" in lowered:
        return APIType.OPENAI_RESPONSES
    if "generatecontent" in lowered or "streamgeneratecontent" in lowered:
        return APIType.GOOGLE
    if headers.get("anthropic-version") or headers.get("x-api-key"):
        return APIType.ANTHROPIC
    if "contents" in body:
        return APIType.GOOGLE
    if "input" in body or "instructions" in body:
        return APIType.OPENAI_RESPONSES
    return APIType.OPENAI_CHAT


def extract_model(api_type: APIType, path: str, body: dict[str, Any], default: str) -> str:
    if body.get("model"):
        return str(body["model"])
    if api_type == APIType.GOOGLE:
        parts = path.split("/models/")
        if len(parts) > 1:
            return parts[-1].split(":")[0]
    return default or "unknown"

