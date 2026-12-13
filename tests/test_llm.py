"""Tests for the OpenAI-compatible LLM adapter using a mock transport."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from evidencelens.errors import ConfigError, GenerationError
from evidencelens.generate.llm import Message, OpenAICompatibleLLM
from evidencelens.generate.profiles import get_profile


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


def _capture(payload: dict[str, object]) -> object:
    def handler(request: httpx.Request) -> httpx.Response:
        payload.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    return handler


def test_savant_profile_omits_temperature_and_sets_effort() -> None:
    captured: dict[str, object] = {}
    llm = OpenAICompatibleLLM(
        "subq-savant-1.4",
        "http://x/v1",
        profile=get_profile("subq-savant"),
        client=_client(_capture(captured)),
    )
    assert llm.complete([Message("user", "hi")]) == "ok"
    assert "temperature" not in captured
    assert captured["reasoning_effort"] == "low"
    assert captured["max_tokens"] == 2048


def test_explicit_temperature_overrides_profile() -> None:
    captured: dict[str, object] = {}
    llm = OpenAICompatibleLLM(
        "subq-savant-1.4",
        "http://x/v1",
        profile=get_profile("subq-savant"),
        client=_client(_capture(captured)),
    )
    llm.complete([Message("user", "hi")], temperature=0.3)
    assert captured["temperature"] == 0.3


def test_default_profile_sends_temperature_zero() -> None:
    captured: dict[str, object] = {}
    llm = OpenAICompatibleLLM("m", "http://x/v1", client=_client(_capture(captured)))
    llm.complete([Message("user", "hi")])
    assert captured["temperature"] == 0.0


def test_unknown_profile_is_rejected() -> None:
    with pytest.raises(ConfigError):
        get_profile("does-not-exist")


def test_usage_is_recorded() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
        )

    llm = OpenAICompatibleLLM("m", "http://x/v1", client=_client(handler))
    llm.complete([Message("user", "hi")])
    assert llm.last_usage is not None
    assert llm.last_usage.prompt_tokens == 3
    assert llm.last_usage.completion_tokens == 2
