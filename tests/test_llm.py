"""Tests for the OpenAI-compatible LLM adapter using a mock transport."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from evidencelens.errors import GenerationError
from evidencelens.generate.llm import Message, OpenAICompatibleLLM


def _client(handler) -> httpx.Client:  # type: ignore[no-untyped-def]
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_posts_chat_completion_and_returns_content() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["json"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    llm = OpenAICompatibleLLM(
        "test-model", "http://localhost:1234/v1/", SecretStr("secret"), client=_client(handler)
    )
    assert llm.complete([Message("user", "hi")]) == "hello"
    assert captured["url"] == "http://localhost:1234/v1/chat/completions"
    assert captured["auth"] == "Bearer secret"
    assert captured["json"]["model"] == "test-model"  # type: ignore[index]


def test_http_error_becomes_generation_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    llm = OpenAICompatibleLLM("m", "http://x/v1", client=_client(handler))
    with pytest.raises(GenerationError):
        llm.complete([Message("user", "hi")])


def test_empty_response_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]})

    llm = OpenAICompatibleLLM("m", "http://x/v1", client=_client(handler))
    with pytest.raises(GenerationError):
        llm.complete([Message("user", "hi")])


def test_malformed_response_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    llm = OpenAICompatibleLLM("m", "http://x/v1", client=_client(handler))
    with pytest.raises(GenerationError):
        llm.complete([Message("user", "hi")])
